"""
Nonlinear Model Predictive Controller (NMPC) for Type-1 Diabetes Glucose Control

This controller implements a model-based nonlinear model predictive controller
with integrated control barrier functions for safe glucose level control through
artificial insulin injection.

The controller uses the patient's internal state (13-dimensional ODE model) to
predict future glucose trajectories and optimize insulin delivery.

The optimization uses a gradient descent method with momentum (conjugate gradient)
to solve the NMPC problem at each time step.
"""
from .base import Controller
from .base import Action
import numpy as np
import logging
from typing import Optional, Dict, Any
from scipy.integrate import ode
import time

logger = logging.getLogger(__name__)


class NMPCController(Controller):
    """
    Nonlinear Model Predictive Controller for glucose regulation.
    
    ARCHITECTURE (Restructured - PID-First with Safety Supervisor):
    ----------------------------------------------------------------
    This controller uses a PID-first approach with NMPC as a safety supervisor:
    
    1. PRIMARY CONTROL: PID controller provides the main control action
       - PID controller responds to current glucose level
       - Provides fast, reactive control
    
    2. SAFETY VERIFICATION: NMPC checks worst-case scenarios
       - Verifies PID output will keep glucose safe even in worst-case:
         * Maximum meal disturbance (unexpected large meal)
         * Minimum insulin sensitivity (worst-case patient response)
         * Combined worst-case scenarios
    
    3. SAFE ADJUSTMENT: If PID violates safety, minimal adjustment applied
       - Binary search finds smallest adjustment needed
       - Ensures glucose stays within safe bounds [bg_min, bg_max]
       - Minimizes deviation from PID output
    
    This architecture combines:
    - Fast reactive control (PID)
    - Predictive safety assurance (NMPC)
    - Minimal intervention (only when needed)
    
    Original optimization-based approach is still available via _optimize() method
    but is now used only for safety verification and adjustment, not primary control.
    
    Parameters
    ----------
    target_bg : float, optional
        Target blood glucose level in mg/dL (default: 140)
    prediction_horizon : int, optional
        Prediction horizon in minutes (default: 60)
    control_horizon : int, optional
        Control horizon in minutes (default: 30)
    sample_time : float, optional
        Controller sample time in minutes (default: 5)
        This is the glucose sampling rate (how often the controller runs)
    ode_time_step : float, optional
        ODE integration time step in minutes (default: 1.0)
        This should be much smaller than sample_time for accurate ODE integration
        For example, if sample_time=5 minutes, ode_time_step=1 minute gives 5 sub-steps per prediction step
    q_weight : float, optional
        Weight for glucose tracking cost (default: 1.0)
    r_weight : float, optional
        Weight for insulin cost (default: 0.1)
    bg_min : float, optional
        Minimum safe blood glucose level in mg/dL (default: 70)
    bg_max : float, optional
        Maximum safe blood glucose level in mg/dL (default: 180)
    barrier_weight : float, optional
        Weight for barrier function penalty J_G(t) in objective function (default: 10.0)
        Higher values enforce stricter safety constraints
    # Cost function tuning parameters (for RL optimization)
    q_terminal_weight : float, optional
        Weight for terminal state tracking cost (default: 2.0)
    r_delta_weight : float, optional
        Weight for rate of change penalty (ΔU) (default: 0.5)
    hypo_penalty_weight : float, optional
        Weight for hypoglycemia penalty (default: 50.0)
    hyper_penalty_weight : float, optional
        Weight for hyperglycemia penalty (default: 20.0)
    zone_transition_smoothness : float, optional
        Smoothness parameter for zone transitions (default: 5.0)
        Higher values = sharper transitions, lower = smoother
    insulin_rate_penalty_weight : float, optional
        Weight for insulin rate constraint violation (default: 100.0)
    delta_u_asymmetry : float, optional
        Asymmetry factor for ΔU penalty (default: 2.0)
        Penalty for increases = delta_u_asymmetry * penalty for decreases
    patient_params : dict, optional
        Patient-specific parameters (if None, will be loaded from info)
    """
    
    def __init__(self, 
                 target_bg: float = 140.0,
                 prediction_horizon: int = 60,
                 control_horizon: int = 30,
                 sample_time: float = 5.0,
                 ode_time_step: float = 1.0,
                 q_weight: float = 2.0,  # Increased for better tracking of target BG
                 r_weight: float = 0.1,
                 bg_min: float = 70.0,
                 bg_max: float = 180.0,
                 barrier_weight: float = 10.0,
                 # Cost function tuning parameters (for RL optimization)
                 q_terminal_weight: float = 3.0,  # Increased for better terminal state tracking
                 r_delta_weight: float = 0.3,  # Reduced to allow more insulin changes when needed
                 hypo_penalty_weight: float = 100.0,  # Increased to prevent hypoglycemia
                 hyper_penalty_weight: float = 15.0,  # Reduced slightly for better hyperglycemia control
                 zone_transition_smoothness: float = 5.0,
                 insulin_rate_penalty_weight: float = 100.0,
                 delta_u_asymmetry: float = 2.0,
                 verbose: bool = True,
                 use_optimization: bool = False,
                 warm_start_reuse: bool = True,
                 pid_P: float = 0.001,
                 pid_I: float = 0.00001,
                 pid_D: float = 0.001,
                 # Optional gain scheduling for supervisor PID (keeps integral state, just updates gains per step)
                 pid_schedule: bool = False,
                 pid_low_bg: float = 90.0,
                 pid_high_bg: float = 180.0,
                 pid_P_low: Optional[float] = None,
                 pid_I_low: Optional[float] = None,
                 pid_D_low: Optional[float] = None,
                 pid_P_mid: Optional[float] = None,
                 pid_I_mid: Optional[float] = None,
                 pid_D_mid: Optional[float] = None,
                 pid_P_high: Optional[float] = None,
                 pid_I_high: Optional[float] = None,
                 pid_D_high: Optional[float] = None,
                 patient_params: Optional[Dict[str, Any]] = None,
                 init_state: Optional[np.ndarray] = None):
        """
        Initialize the NMPC controller.
        
        Note: init_state parameter is for compatibility with base Controller class,
        but NMPC doesn't require it since it uses patient_state from info.
        """
        super().__init__(init_state if init_state is not None else np.zeros(13))
        
        # Controller parameters
        self.target_bg = target_bg
        self.prediction_horizon = prediction_horizon
        self.control_horizon = control_horizon
        self.sample_time = sample_time
        self.ode_time_step = ode_time_step
        self.q_weight = q_weight
        self.r_weight = r_weight
        self.bg_min = bg_min
        self.bg_max = bg_max
        self.barrier_weight = barrier_weight  # Weight for barrier function penalty
        
        # Cost function tuning parameters (for RL optimization)
        self.q_terminal_weight = q_terminal_weight
        self.r_delta_weight = r_delta_weight
        self.hypo_penalty_weight = hypo_penalty_weight
        self.hyper_penalty_weight = hyper_penalty_weight
        self.zone_transition_smoothness = zone_transition_smoothness
        self.insulin_rate_penalty_weight = insulin_rate_penalty_weight
        self.delta_u_asymmetry = delta_u_asymmetry
        
        # Patient parameters (will be set from info if not provided)
        self.patient_params = patient_params
        self.verbose = verbose
        # Control architecture toggle:
        # - If False (default), run PID-first and only use the model for safety verification + minimal adjustment.
        # - If True, run NMPC optimization every step (slower; relies on model fidelity).
        self.use_optimization = bool(use_optimization)
        self.pid_P = float(pid_P)
        self.pid_I = float(pid_I)
        self.pid_D = float(pid_D)
        self.pid_schedule = bool(pid_schedule)
        self.pid_low_bg = float(pid_low_bg)
        self.pid_high_bg = float(pid_high_bg)
        self.pid_P_low = self.pid_P if pid_P_low is None else float(pid_P_low)
        self.pid_I_low = self.pid_I if pid_I_low is None else float(pid_I_low)
        self.pid_D_low = self.pid_D if pid_D_low is None else float(pid_D_low)
        self.pid_P_mid = self.pid_P if pid_P_mid is None else float(pid_P_mid)
        self.pid_I_mid = self.pid_I if pid_I_mid is None else float(pid_I_mid)
        self.pid_D_mid = self.pid_D if pid_D_mid is None else float(pid_D_mid)
        self.pid_P_high = self.pid_P if pid_P_high is None else float(pid_P_high)
        self.pid_I_high = self.pid_I if pid_I_high is None else float(pid_I_high)
        self.pid_D_high = self.pid_D if pid_D_high is None else float(pid_D_high)
        # Warm-start behavior:
        # - If enabled, reuse the previous optimal control sequence in a receding-horizon manner:
        #   shift ΔU(t-1) by one step and use it as the initial guess at time t.
        # This typically reduces iterations dramatically vs "cold" initialization.
        self.warm_start_reuse = warm_start_reuse
        
        # Internal state for NMPC
        self.current_state = None
        self.last_action = None
        self.solver_initialized = False
        
        # Optimization parameters (from MATLAB code)
        self.NP = prediction_horizon  # Prediction steps
        self.Nopt = 100  # Max number of optimization iterations
        self.opt_rate = 1.0  # Learning rate of optimization method
        self.acc = 1e-3  # Minimum accuracy of optimization method
        self.max_time = 100  # Maximum computation time (seconds)
        
        # Aliases for optimization parameters (for convenience)
        self.max_iterations = self.Nopt
        self.learning_rate = self.opt_rate
        self.convergence_tolerance = self.acc
        self.max_optimization_time = self.max_time
        
        # Multi-start heuristic parameters
        self.use_multi_start = False  # Enable multi-start optimization
        self.num_starting_points = 3  # Number of random starting points (including warm start)
        self.parallel_starts = False  # Run starts in parallel (requires multiprocessing)
        self.start_point_spread = 0.3  # Spread of random starting points (fraction of constraint range)
        
        # Control parameters
        self.insulin_max = 2.5  # Maximum insulin rate (U/min)
        self.insulin_min = 0.0  # Minimum insulin rate (U/min)
        
        # PID controller for initial guess (warm start)
        from .pid_ctrller import PIDController
        self.pid_controller = PIDController(P=self.pid_P, I=self.pid_I, D=self.pid_D, target=target_bg)
        
        # History for debugging/analysis
        self.prediction_history = []
        self.optimization_history = []
        
        # Track last insulin rate for ΔU optimization
        self._last_insulin_rate = None
        # Track last optimized ΔU sequence for receding-horizon warm start (length = control_horizon)
        self._last_delta_u_sequence: Optional[np.ndarray] = None
        
    def policy(self, observation, reward, done, **info):
        """
        Compute control action using NMPC.
        
        Parameters
        ----------
        observation : namedtuple
            Contains CGM (continuous glucose monitor reading) in mg/dL
        reward : float
            Current reward (not used by NMPC)
        done : bool
            Whether simulation is done
        **info : dict
            Additional information containing:
            - patient_state: 13-dimensional state vector
            - patient_name: name of the patient
            - sample_time: environment sample time
            - meal: current CHO intake (g/min)
            - time: current simulation time
            - bg: current blood glucose (mg/dL)
        
        Returns
        -------
        action : Action
            Namedtuple with basal and bolus insulin rates (U/min)
        """
        if done:
            return Action(basal=0.0, bolus=0.0)
        
        # Extract information from info dict
        patient_state = info.get('patient_state')
        patient_name = info.get('patient_name')
        env_sample_time = info.get('sample_time', self.sample_time)
        meal = info.get('meal', 0.0)  # g/min
        current_bg = info.get('bg', observation.CGM)
        param_mods = info.get("param_mods", {}) or {}
        
        # Load patient parameters if not already loaded
        if self.patient_params is None and patient_name is not None:
            self.patient_params = self._load_patient_params(patient_name)
        
        # Store current state and patient name for use in optimization
        self.current_state = patient_state.copy() if patient_state is not None else None
        self._current_patient_name = patient_name
        
        # Solve NMPC optimization problem
        try:
            action = self._solve_nmpc(
                current_state=patient_state,
                current_bg=current_bg,
                cgm_reading=observation.CGM,
                meal=meal,
                sample_time=env_sample_time,
                patient_name=patient_name,
                param_mods=param_mods,
            )
        except Exception as e:
            logger.error(f"NMPC solver failed: {e}")
            # Fallback to safe action (basal only)
            action = self._fallback_action()
        
        self.last_action = action
        return action
    
    def _solve_nmpc(self, 
                     current_state: np.ndarray,
                     current_bg: float,
                     cgm_reading: float,
                     meal: float,
                     sample_time: float,
                     patient_name: Optional[str] = None,
                     param_mods: Optional[Dict[str, Any]] = None) -> Action:
        """
        Solve NMPC using HYBRID approach: NMPC optimization with PID warm start.
        
        NEW ARCHITECTURE (Improved):
        1. Get PID controller output (warm start for NMPC)
        2. Use NMPC optimization directly with PID as initial guess
        3. Check worst-case safety of NMPC-optimized solution
        4. If safe, use NMPC solution; otherwise find safe adjustment
        
        This leverages NMPC's predictive optimization while using PID for fast warm start.
        
        Parameters
        ----------
        current_state : np.ndarray
            13-dimensional patient state vector
        current_bg : float
            Current blood glucose (mg/dL)
        cgm_reading : float
            CGM sensor reading (mg/dL)
        meal : float
            Current meal/CHO intake (g/min)
        sample_time : float
            Environment sample time (minutes)
        
        Returns
        -------
        action : Action
            Safe insulin action (basal, bolus) in U/min
        """
        # Step 1: Get PID controller output (warm start for NMPC)
        try:
            # Optional gain scheduling: update gains based on current CGM without resetting PID state.
            if self.pid_schedule:
                if cgm_reading < self.pid_low_bg:
                    self.pid_controller.P = self.pid_P_low
                    self.pid_controller.I = self.pid_I_low
                    self.pid_controller.D = self.pid_D_low
                elif cgm_reading > self.pid_high_bg:
                    self.pid_controller.P = self.pid_P_high
                    self.pid_controller.I = self.pid_I_high
                    self.pid_controller.D = self.pid_D_high
                else:
                    self.pid_controller.P = self.pid_P_mid
                    self.pid_controller.I = self.pid_I_mid
                    self.pid_controller.D = self.pid_D_mid

            pid_action = self.pid_controller.policy(
                observation=type('obj', (object,), {'CGM': cgm_reading})(),
                reward=0.0,
                done=False,
                sample_time=sample_time
            )
            
            pid_insulin_rate = pid_action.basal + pid_action.bolus
            
            # Check for NaN in PID output
            if not np.isfinite(pid_insulin_rate):
                logger.warning(f"NaN/inf in PID output: {pid_insulin_rate}, using basal")
                pid_insulin_rate = self._compute_basal()
        except Exception as e:
            logger.error(f"Error in PID controller: {e}, using basal")
            pid_insulin_rate = self._compute_basal()
        
        # Clip PID output to reasonable bounds
        pid_insulin_rate = np.clip(pid_insulin_rate, self.insulin_min, self.insulin_max)
        
        if self.verbose:
            logger.debug(f"PID warm start: {pid_insulin_rate:.6f} U/min")
        
        # Step 2: Either (a) keep PID as the primary action, or (b) run NMPC optimization.
        if not self.use_optimization:
            optimal_insulin_rate = float(pid_insulin_rate)
            self._last_insulin_rate = optimal_insulin_rate
            self._last_delta_u_sequence = None
        else:
            # Prepare state and parameters for optimization
            x = current_state.copy()
            xd = np.array([self.target_bg])  # Desired BG

            # Get previous insulin rate (for ΔU optimization)
            if self._last_insulin_rate is None:
                u_prev = float(pid_insulin_rate)
            else:
                u_prev = float(self._last_insulin_rate)

            # Prepare other parameters
            other_params = {
                'meal': meal,
                'patient_params': self.patient_params,
                'patient_name': patient_name,
                'last_Qsto': current_state[0] + current_state[1] if current_state is not None else 0,
                'last_foodtaken': 0,
                'u_prev': u_prev,
                'param_mods': param_mods or {},
            }

            try:
                # Build initial guess for ΔU over the control horizon (NC steps).
                # Prefer a true receding-horizon warm start (shift previous optimal sequence),
                # falling back to PID-based initialization when unavailable.
                NC = int(self.control_horizon)

                delta_u_initial: np.ndarray
                if (
                    self.warm_start_reuse
                    and isinstance(self._last_delta_u_sequence, np.ndarray)
                    and self._last_delta_u_sequence.shape == (NC,)
                    and np.all(np.isfinite(self._last_delta_u_sequence))
                ):
                    # Receding-horizon reuse: shift ΔU sequence by 1 and pad with 0
                    delta_u_initial = np.empty((NC,), dtype=np.float64)
                    if NC > 1:
                        delta_u_initial[:-1] = self._last_delta_u_sequence[1:]
                    delta_u_initial[-1] = 0.0
                else:
                    # PID fallback: initialize ΔU as a constant sequence
                    delta_u_initial_scalar = float(pid_insulin_rate - u_prev)
                    delta_u_initial = np.full((NC,), delta_u_initial_scalar, dtype=np.float64)

                # Optimize ΔU sequence
                optimal_delta_u = self._optimize(
                    x=x,
                    xd=xd,
                    u_old=delta_u_initial,
                    DT=sample_time,
                    NP=self.NP,
                    maxiteration=self.max_iterations,
                    alfa=self.learning_rate,
                    acc=self.convergence_tolerance,
                    other=other_params,
                    max_time=self.max_optimization_time
                )

                # Convert optimal ΔU back to absolute insulin
                if isinstance(optimal_delta_u, np.ndarray) and len(optimal_delta_u) > 0:
                    optimal_insulin_rate = u_prev + float(optimal_delta_u[0])
                else:
                    optimal_insulin_rate = u_prev + float(delta_u_initial[0]) if NC > 0 else u_prev

                optimal_insulin_rate = float(np.clip(optimal_insulin_rate, self.insulin_min, self.insulin_max))

                # Store for next iteration
                self._last_insulin_rate = optimal_insulin_rate
                if isinstance(optimal_delta_u, np.ndarray) and optimal_delta_u.shape == (NC,) and np.all(np.isfinite(optimal_delta_u)):
                    self._last_delta_u_sequence = optimal_delta_u.astype(np.float64, copy=True)
                else:
                    self._last_delta_u_sequence = None

                logger.debug(
                    f"NMPC optimized: {optimal_insulin_rate:.6f} U/min (from PID: {pid_insulin_rate:.6f})"
                )

            except Exception as e:
                if self.verbose:
                    logger.warning(f"NMPC optimization failed: {e}, falling back to PID")
                optimal_insulin_rate = float(pid_insulin_rate)
                self._last_insulin_rate = optimal_insulin_rate
                self._last_delta_u_sequence = None
        
        # Step 3: Check worst-case safety of NMPC-optimized solution
        is_safe, worst_case_bg_min, worst_case_bg_max = self._check_worst_case_safety(
            current_state=current_state,
            current_bg=current_bg,
            insulin_rate=optimal_insulin_rate,
            meal=meal,
            sample_time=sample_time,
            patient_name=patient_name,
            param_mods=param_mods,
        )
        
        # Step 4: If NMPC solution is safe, use it directly
        if is_safe:
            if self.verbose:
                logger.debug(f"NMPC solution is safe in worst-case scenarios. Using NMPC output.")
            basal = self._compute_basal()
            bolus = max(0, optimal_insulin_rate - basal)
            return Action(basal=basal, bolus=bolus)
        
        # Step 5: NMPC solution violates safety - find safe adjustment
        if self.verbose:
            logger.warning(f"NMPC solution violates worst-case safety bounds. "
                          f"Worst-case BG range: [{worst_case_bg_min:.1f}, {worst_case_bg_max:.1f}] mg/dL. "
                          f"Finding safe adjustment...")
        
        safe_insulin_rate = self._find_safe_adjustment(
            current_state=current_state,
            current_bg=current_bg,
            pid_insulin_rate=optimal_insulin_rate,  # Use NMPC output as reference
            meal=meal,
            sample_time=sample_time,
            patient_name=patient_name,
            worst_case_bg_min=worst_case_bg_min,
            worst_case_bg_max=worst_case_bg_max,
            param_mods=param_mods,
        )
        
        # Store safe rate for next iteration
        self._last_insulin_rate = safe_insulin_rate
        
        basal = self._compute_basal()
        bolus = max(0, safe_insulin_rate - basal)
        
        if self.verbose:
            logger.debug(f"Safe adjustment: NMPC={optimal_insulin_rate:.6f} -> Safe={safe_insulin_rate:.6f} U/min")
        
        return Action(basal=basal, bolus=bolus)
    
    def _check_worst_case_safety(self,
                                  current_state: np.ndarray,
                                  current_bg: float,
                                  insulin_rate: float,
                                  meal: float,
                                  sample_time: float,
                                  patient_name: Optional[str] = None,
                                  param_mods: Optional[Dict[str, Any]] = None) -> tuple:
        """
        Check if insulin rate is safe in worst-case scenarios.
        
        Worst-case scenarios considered:
        1. Maximum meal disturbance (unexpected large meal, transient)
        2. Minimum insulin sensitivity (worst-case patient response)
        3. Combined worst case (large meal + reduced sensitivity)
        
        Uses realistic assumptions:
        - Meals are transient (max 15 minutes duration)
        - Shorter prediction horizon (30-60 minutes for worst-case checks)
        - Realistic meal rates (25-30 g/min max)
        
        Parameters
        ----------
        current_state : np.ndarray
            Current patient state
        current_bg : float
            Current blood glucose (mg/dL)
        insulin_rate : float
            Insulin rate to check (U/min)
        meal : float
            Current meal (g/min)
        sample_time : float
            Sample time (minutes)
        patient_name : str, optional
            Patient name for parameter loading
        
        Returns
        -------
        is_safe : bool
            True if insulin rate is safe in worst-case scenarios
        worst_case_bg_min : float
            Minimum BG predicted in worst-case scenarios
        worst_case_bg_max : float
            Maximum BG predicted in worst-case scenarios
        """
        # ADAPTIVE worst-case parameters based on current BG
        bg_margin = 15.0  # mg/dL margin for adaptive thresholds
        
        if current_bg > self.bg_max:
            # Already hyperglycemic - use realistic assumptions (allow more insulin)
            max_meal_rate = 10.0  # Smaller worst-case meal
            max_meal_duration = 6.0  # Shorter meal duration
            insulin_sensitivity_factor = 0.95  # Higher sensitivity (less conservative)
            worst_case_horizon_minutes = 15.0  # Shorter horizon
            MAX_REALISTIC_BG = 300.0  # Lower cap
        elif current_bg < self.bg_min:
            # Already hypoglycemic - be very conservative (prevent further drops)
            max_meal_rate = 5.0  # Very small worst-case meal
            max_meal_duration = 5.0  # Very short meal duration
            insulin_sensitivity_factor = 0.85  # Lower sensitivity (more conservative)
            worst_case_horizon_minutes = 10.0  # Very short horizon
            MAX_REALISTIC_BG = 250.0  # Lower cap
        elif current_bg > self.bg_max - bg_margin:
            # Near upper bound - use moderate-conservative assumptions
            max_meal_rate = 12.0
            max_meal_duration = 7.0
            insulin_sensitivity_factor = 0.90
            worst_case_horizon_minutes = 18.0
            MAX_REALISTIC_BG = 320.0
        elif current_bg < self.bg_min + bg_margin:
            # Near lower bound - use conservative assumptions
            max_meal_rate = 8.0
            max_meal_duration = 6.0
            insulin_sensitivity_factor = 0.88
            worst_case_horizon_minutes = 12.0
            MAX_REALISTIC_BG = 280.0
        else:
            # Normal BG range - use moderate assumptions
            max_meal_rate = 15.0
            max_meal_duration = 8.0
            insulin_sensitivity_factor = 0.90
            worst_case_horizon_minutes = 20.0
            MAX_REALISTIC_BG = 350.0
        worst_case_horizon_steps = min(
            int(np.ceil(worst_case_horizon_minutes / sample_time)),
            self.NP  # Don't exceed normal prediction horizon
        )
        
        # Prepare worst-case scenarios with transient meals
        worst_case_scenarios = [
            {
                'name': 'large_meal_transient',
                'meal_rate': max_meal_rate,
                'meal_duration': max_meal_duration,
                'insulin_multiplier': 1.0  # Normal insulin sensitivity
            },
            {
                'name': 'reduced_sensitivity',
                'meal_rate': meal,  # Current meal
                'meal_duration': max_meal_duration if meal > 0 else 0,
                'insulin_multiplier': insulin_sensitivity_factor  # Reduced sensitivity
            },
            {
                'name': 'combined_worst_case',
                'meal_rate': max_meal_rate,
                'meal_duration': max_meal_duration,
                'insulin_multiplier': insulin_sensitivity_factor
            }
        ]
        
        worst_case_bg_min = float('inf')
        worst_case_bg_max = float('-inf')
        
        # Other parameters for prediction
        other_params = {
            'meal': meal,
            'patient_params': self.patient_params,
            'patient_name': patient_name,
            'last_Qsto': current_state[0] + current_state[1] if current_state is not None else 0,
            'last_foodtaken': 0,
            'u_prev': insulin_rate,
            'param_mods': param_mods or {},
        }
        
        # Check each worst-case scenario
        for scenario in worst_case_scenarios:
            # Adjust insulin for sensitivity
            adjusted_insulin = insulin_rate * scenario['insulin_multiplier']
            
            # Predict forward with transient meal
            bg_predictions = self._predict_glucose_trajectory_transient(
                current_state=current_state,
                insulin_rate=adjusted_insulin,
                meal_rate=scenario['meal_rate'],
                meal_duration=scenario['meal_duration'],
                sample_time=sample_time,
                horizon_steps=worst_case_horizon_steps,
                other_params=other_params
            )
            
            # Cap unrealistic predictions
            bg_predictions = np.clip(bg_predictions, 0, MAX_REALISTIC_BG)
            
            # Find min/max BG in prediction
            bg_min = np.min(bg_predictions)
            bg_max = np.max(bg_predictions)
            
            worst_case_bg_min = min(worst_case_bg_min, bg_min)
            worst_case_bg_max = max(worst_case_bg_max, bg_max)
            
            logger.debug(f"Scenario '{scenario['name']}': BG range [{bg_min:.1f}, {bg_max:.1f}] mg/dL "
                        f"(horizon: {worst_case_horizon_steps} steps, meal: {scenario['meal_rate']:.1f} g/min "
                        f"for {scenario['meal_duration']:.1f} min)")
        
        # Sanity check: cap unrealistic predictions
        if worst_case_bg_max > MAX_REALISTIC_BG:
            logger.warning(f"Worst-case BG prediction capped at {MAX_REALISTIC_BG} mg/dL "
                          f"(was {worst_case_bg_max:.1f} mg/dL)")
            worst_case_bg_max = MAX_REALISTIC_BG
        
        # Check if worst-case predictions violate safety bounds
        is_safe = (worst_case_bg_min >= self.bg_min) and (worst_case_bg_max <= self.bg_max)
        
        return is_safe, worst_case_bg_min, worst_case_bg_max
    
    def _predict_glucose_trajectory(self,
                                    current_state: np.ndarray,
                                    insulin_rate: float,
                                    meal_rate: float,
                                    sample_time: float,
                                    other_params: dict) -> np.ndarray:
        """
        Predict glucose trajectory over prediction horizon.
        
        Parameters
        ----------
        current_state : np.ndarray
            Current patient state
        insulin_rate : float
            Insulin rate (U/min)
        meal_rate : float
            Meal rate (g/min)
        sample_time : float
            Sample time (minutes)
        other_params : dict
            Additional parameters
        
        Returns
        -------
        bg_predictions : np.ndarray
            Predicted BG values over horizon (mg/dL)
        """
        NP = self.NP
        z = np.zeros((len(current_state), NP + 1))
        z[:, 0] = current_state.copy()
        dz0 = np.zeros(len(current_state))
        
        # Convert insulin to array format
        u_for_model = np.array([insulin_rate])
        
        # Update meal in other_params
        scenario_params = other_params.copy()
        scenario_params['meal'] = meal_rate
        
        # ODE time step
        ode_dt = self.ode_time_step
        num_ode_steps = max(1, int(np.ceil(sample_time / ode_dt)))
        actual_ode_dt = sample_time / num_ode_steps
        
        bg_predictions = np.zeros(NP + 1)
        Vg = self._get_param('Vg', 1.0)
        bg_predictions[0] = current_state[3] * Vg  # Initial BG
        
        # Predict forward
        for i in range(NP):
            z_current = z[:, i].copy()
            
            for ode_step in range(num_ode_steps):
                out_temp, dz = self._patient_model_step(z_current, u_for_model, dz0, scenario_params)
                
                if not np.all(np.isfinite(dz)):
                    dz = np.nan_to_num(dz, nan=0.0, posinf=0.0, neginf=0.0)
                
                z_current = z_current + dz * actual_ode_dt
                
                if not np.all(np.isfinite(z_current)):
                    z_current = np.nan_to_num(z_current, nan=z[:, i], posinf=z[:, i], neginf=z[:, i])
            
            z[:, i+1] = z_current
            bg_predictions[i+1] = z[:, i+1][3] * Vg
        
        return bg_predictions
    
    def _predict_glucose_trajectory_transient(self,
                                              current_state: np.ndarray,
                                              insulin_rate: float,
                                              meal_rate: float,
                                              meal_duration: float,
                                              sample_time: float,
                                              horizon_steps: int,
                                              other_params: dict) -> np.ndarray:
        """
        Predict glucose trajectory with transient meal (meal decays after duration).
        
        This method models meals as transient disturbances that decay over time,
        rather than constant rates. This is more realistic for worst-case safety checking.
        
        Parameters
        ----------
        current_state : np.ndarray
            Current patient state
        insulin_rate : float
            Insulin rate (U/min)
        meal_rate : float
            Peak meal rate (g/min)
        meal_duration : float
            Duration of meal (minutes). After this, meal rate decays to zero.
        sample_time : float
            Sample time (minutes)
        horizon_steps : int
            Number of prediction steps (shorter than full horizon)
        other_params : dict
            Additional parameters
        
        Returns
        -------
        bg_predictions : np.ndarray
            Predicted BG values over horizon (mg/dL)
        """
        z = np.zeros((len(current_state), horizon_steps + 1))
        z[:, 0] = current_state.copy()
        dz0 = np.zeros(len(current_state))
        
        # Convert insulin to array format
        u_for_model = np.array([insulin_rate])
        
        # ODE time step
        ode_dt = self.ode_time_step
        num_ode_steps = max(1, int(np.ceil(sample_time / ode_dt)))
        actual_ode_dt = sample_time / num_ode_steps
        
        bg_predictions = np.zeros(horizon_steps + 1)
        Vg = self._get_param('Vg', 1.0)
        bg_predictions[0] = current_state[3] * Vg  # Initial BG
        
        # Predict forward with transient meal
        for i in range(horizon_steps):
            z_current = z[:, i].copy()
            
            # Calculate current time in prediction
            current_time = i * sample_time
            
            # Calculate transient meal rate (constant during meal_duration, then zero)
            if meal_duration > 0 and current_time < meal_duration:
                # Meal is at peak rate during meal_duration
                current_meal_rate = meal_rate
            else:
                # Meal has ended
                current_meal_rate = 0.0
            
            # Update meal in scenario params
            scenario_params = other_params.copy()
            scenario_params['meal'] = current_meal_rate
            scenario_params['u_prev'] = insulin_rate
            
            # Integrate over ODE steps
            for ode_step in range(num_ode_steps):
                # Calculate meal rate for this ODE step (within the sample time)
                ode_time = current_time + ode_step * actual_ode_dt
                if meal_duration > 0 and ode_time < meal_duration:
                    # Meal is at peak rate during meal_duration
                    ode_meal_rate = meal_rate
                else:
                    # Meal has ended
                    ode_meal_rate = 0.0
                
                scenario_params['meal'] = ode_meal_rate
                
                out_temp, dz = self._patient_model_step(z_current, u_for_model, dz0, scenario_params)
                
                if not np.all(np.isfinite(dz)):
                    dz = np.nan_to_num(dz, nan=0.0, posinf=0.0, neginf=0.0)
                
                z_current = z_current + dz * actual_ode_dt
                
                if not np.all(np.isfinite(z_current)):
                    z_current = np.nan_to_num(z_current, nan=z[:, i], posinf=z[:, i], neginf=z[:, i])
            
            z[:, i+1] = z_current
            bg_predictions[i+1] = z[:, i+1][3] * Vg
        
        return bg_predictions
    
    def _find_safe_adjustment(self,
                              current_state: np.ndarray,
                              current_bg: float,
                              pid_insulin_rate: float,
                              meal: float,
                              sample_time: float,
                              patient_name: Optional[str] = None,
                              worst_case_bg_min: float = None,
                              worst_case_bg_max: float = None,
                              param_mods: Optional[Dict[str, Any]] = None) -> float:
        """
        Find minimal adjustment to PID output to ensure safety.
        
        Uses binary search to find the smallest adjustment needed.
        
        Parameters
        ----------
        current_state : np.ndarray
            Current patient state
        current_bg : float
            Current blood glucose (mg/dL)
        pid_insulin_rate : float
            PID controller output (U/min)
        meal : float
            Current meal (g/min)
        sample_time : float
            Sample time (minutes)
        patient_name : str, optional
            Patient name
        worst_case_bg_min : float, optional
            Worst-case minimum BG from previous check
        worst_case_bg_max : float, optional
            Worst-case maximum BG from previous check
        
        Returns
        -------
        safe_insulin_rate : float
            Adjusted insulin rate that ensures safety (U/min)
        """
        # Determine adjustment direction based on worst-case violations
        if worst_case_bg_min is not None and worst_case_bg_min < self.bg_min:
            # Hypoglycemia risk - reduce insulin
            adjustment_direction = -1
            min_insulin = self.insulin_min
            max_insulin = pid_insulin_rate
        elif worst_case_bg_max is not None and worst_case_bg_max > self.bg_max:
            # Hyperglycemia risk - increase insulin
            adjustment_direction = 1
            min_insulin = pid_insulin_rate
            max_insulin = self.insulin_max
        else:
            # Default: try to reduce insulin for safety
            adjustment_direction = -1
            min_insulin = self.insulin_min
            max_insulin = pid_insulin_rate
        
        # Binary search for safe insulin rate
        tolerance = 0.01  # U/min tolerance
        max_iterations = 20
        
        safe_insulin_rate = pid_insulin_rate
        
        for iteration in range(max_iterations):
            test_insulin = (min_insulin + max_insulin) / 2.0
            
            # Check safety with test insulin
            is_safe, bg_min, bg_max = self._check_worst_case_safety(
                current_state=current_state,
                current_bg=current_bg,
                insulin_rate=test_insulin,
                meal=meal,
                sample_time=sample_time,
                patient_name=patient_name,
                param_mods=param_mods,
            )
            
            if is_safe:
                safe_insulin_rate = test_insulin
                max_insulin = test_insulin  # Try lower values
            else:
                if adjustment_direction > 0:
                    min_insulin = test_insulin  # Need more insulin
                else:
                    max_insulin = test_insulin  # Need less insulin
            
            # Check convergence
            if abs(max_insulin - min_insulin) < tolerance:
                break
        
        # Final safety check
        is_safe_final, _, _ = self._check_worst_case_safety(
            current_state=current_state,
            current_bg=current_bg,
            insulin_rate=safe_insulin_rate,
            meal=meal,
            sample_time=sample_time,
            patient_name=patient_name,
            param_mods=param_mods,
        )
        
        if not is_safe_final:
            # Improved fallback: use smarter logic based on current BG and PID output
            if current_bg < self.bg_min:
                # Hypoglycemia - use very conservative (low insulin) to prevent further drop
                safe_insulin_rate = self._compute_basal() * 0.3
            elif current_bg > self.bg_max:
                # Hyperglycemia - use aggressive insulin, but consider PID output
                # If PID suggests high insulin, trust it (it's responding to high BG)
                if pid_insulin_rate > self._compute_basal() * 1.5:
                    # PID is already aggressive - use it (maybe slightly reduced)
                    safe_insulin_rate = pid_insulin_rate * 0.9
                else:
                    # PID is conservative - use more aggressive approach
                    safe_insulin_rate = min(self.insulin_max, self._compute_basal() * 2.5)
                safe_insulin_rate = min(safe_insulin_rate, self.insulin_max)
            elif current_bg > self.target_bg + 20:
                # Above target but within bounds - use PID or moderate increase
                safe_insulin_rate = max(pid_insulin_rate, self._compute_basal() * 1.5)
                safe_insulin_rate = min(safe_insulin_rate, self.insulin_max)
            elif current_bg < self.target_bg - 20:
                # Below target but within bounds - use conservative approach
                safe_insulin_rate = max(pid_insulin_rate, self._compute_basal() * 0.8)
            else:
                # Near target - use PID output or basal
                safe_insulin_rate = max(pid_insulin_rate, self._compute_basal())
        
        return np.clip(safe_insulin_rate, self.insulin_min, self.insulin_max)
    
    def _optimize(self, x, xd, u_old, DT, NP, maxiteration, alfa, acc, other, max_time):
        """
        Optimize control input using gradient descent with momentum.
        
        Converted from MATLAB optimize() function.
        Uses conjugate gradient momentum for faster convergence.
        
        Parameters
        ----------
        x : np.ndarray
            Current patient state (13-dimensional)
        xd : np.ndarray
            Desired/target state
        u_old : np.ndarray
            Previous control input (initial guess)
        DT : float
            Time step (minutes)
        NP : int
            Prediction horizon steps
        maxiteration : int
            Maximum optimization iterations
        alfa : float
            Learning rate
        acc : float
            Minimum accuracy/convergence tolerance
        other : dict
            Additional parameters (meal, patient_params, etc.)
        max_time : float
            Maximum computation time (seconds)
        
        Returns
        -------
        U : np.ndarray
            Optimized control input
        """
        # Ensure u_old is a numpy array (handle scalar input)
        if isinstance(u_old, (int, float, np.integer, np.floating)):
            # Convert scalar to array (control horizon length)
            # Use control_horizon if available, otherwise use 1
            NC = getattr(self, 'control_horizon', 1)
            u_old = np.full(NC, float(u_old), dtype=np.float64)
        elif not isinstance(u_old, np.ndarray):
            # Convert other types to array
            u_old = np.asarray(u_old, dtype=np.float64)
            if u_old.ndim == 0:  # Scalar array
                NC = getattr(self, 'control_horizon', 1)
                u_old = np.full(NC, float(u_old), dtype=np.float64)
        
        Un = u_old.copy()
        n = len(Un)
        maxiter = maxiteration
        dx = np.ones_like(Un)
        stop = 0
        fx = 0
        CG = np.zeros_like(Un)  # Conjugate gradient
        CG_o = CG.copy()
        bet = 0.5
        
        start_time = time.time()
        MPC_time = 0
        
        # Debug: log initial state
        u_prev = other.get('u_prev', self._compute_basal())
        initial_cost = self._mainfun(xd, x, u_old, DT, NP, other)
        logger.debug(f"NMPC optimization start: ΔU_old={u_old[0]:.6f}, U_prev={u_prev:.6f}, "
                    f"U_initial={u_prev + u_old[0]:.6f}, initial_cost={initial_cost:.2f}")
        
        while stop < maxiter and np.linalg.norm(dx, 2) > acc and MPC_time < max_time:
            stop += 1
            fx = self._mainfun(xd, x, Un, DT, NP, other)
            
            # Check for NaN in objective
            if not np.isfinite(fx):
                logger.error(f"NaN/inf in objective function at iteration {stop}: fx={fx}")
                logger.error(f"  Un={Un}, x={x[:5] if len(x) > 5 else x}")
                break  # Exit optimization loop
            
            dxo = dx.copy()
            CGo = CG.copy()
            
            # Compute gradient
            dx = self._dot_fun(Un, n, fx, xd, x, DT, NP, other)
            
            # Check for NaN in gradient
            if not np.all(np.isfinite(dx)):
                logger.error(f"NaN/inf in gradient at iteration {stop}: dx={dx}")
                dx = np.nan_to_num(dx, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Conjugate gradient update
            CG = -dx + bet * CG
            
            # Check for NaN in conjugate gradient
            if not np.all(np.isfinite(CG)):
                logger.error(f"NaN/inf in conjugate gradient at iteration {stop}: CG={CG}")
                CG = np.nan_to_num(CG, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Update control with momentum
            # Original MATLAB: UUU=Un-diag([1;.0;.0;.0;.0])*diag(CG)*dx;
            # Simplified: UUU = Un - alfa * CG * dx (element-wise)
            UUU = Un - alfa * CG * dx
            
            # Check for NaN in control update
            if not np.all(np.isfinite(UUU)):
                logger.error(f"NaN/inf in control update at iteration {stop}: UUU={UUU}")
                UUU = Un.copy()  # Fallback to previous value
            
            # Apply ΔU constraints (CBF constraint)
            # Get current BG to set adaptive bounds
            u_prev = other.get('u_prev', self._compute_basal())
            # Get current BG from state (approximate - state[3] is glucose)
            current_bg_approx = x[3] * self._get_param('Vg', 1.0) if len(x) > 3 else 140.0
            
            # Adaptive ΔU bounds based on current BG.
            #
            # IMPORTANT: Insulin is in U/min, so ΔU=1.0 U/min is extremely large and can
            # cause catastrophic hypoglycemia. Keep ΔU within a realistic per-step change.
            #
            # Heuristic bounds:
            # - Near/under low BG: do NOT allow increases; allow modest decreases.
            # - Normal range: small symmetric changes.
            # - Hyperglycemia: allow slightly larger increases, still bounded.
            if current_bg_approx < self.bg_min:
                delta_u_max = 0.0     # never increase insulin when already low
                delta_u_min = -0.10   # allow decreasing insulin to recover
            elif current_bg_approx > 250.0:
                delta_u_max = 0.20
                delta_u_min = -0.10
            elif current_bg_approx > self.bg_max:
                delta_u_max = 0.10
                delta_u_min = -0.10
            else:
                delta_u_max = 0.05
                delta_u_min = -0.05
            
            UUU[0] = np.clip(UUU[0], delta_u_min, delta_u_max)
            
            # Also check that absolute insulin (U_prev + ΔU) stays within bounds
            u_absolute = u_prev + UUU[0]
            if u_absolute > self.insulin_max:
                UUU[0] = self.insulin_max - u_prev  # Limit ΔU to keep U within max
            elif u_absolute < self.insulin_min:
                UUU[0] = self.insulin_min - u_prev  # Limit ΔU to keep U within min
            
            # Evaluate new objective
            fxx = self._mainfun(xd, x, UUU, DT, NP, other)
            
            # Check for NaN in new objective
            if not np.isfinite(fxx):
                logger.error(f"NaN/inf in new objective at iteration {stop}: fxx={fxx}")
                fxx = fx + 1.0  # Make it worse so we don't accept it
            
            # Debug: log every 10 iterations
            if stop % 10 == 0 or stop == 1:
                u_prev = other.get('u_prev', self._compute_basal())
                u_abs = u_prev + Un[0]
                u_new_abs = u_prev + UUU[0]
                logger.debug(f"Iter {stop}: ΔU={Un[0]:.6f}, U_abs={u_abs:.6f}, cost={fx:.2f}, "
                           f"gradient_norm={np.linalg.norm(dx, 2):.6f}, ΔU_new={UUU[0]:.6f}, "
                           f"U_new_abs={u_new_abs:.6f}, cost_new={fxx:.2f}")
            
            # Adaptive learning rate
            if fxx < fx and np.isfinite(fxx):
                Un = UUU.copy()
                alfa = alfa * 1.1
            else:
                alfa = alfa * 0.9
            
            # Update momentum parameter
            cg_norm = np.linalg.norm(CG)
            cgo_norm = np.linalg.norm(CGo)
            
            if cg_norm > 0.1 and cgo_norm > 1e-10:
                bet = cg_norm / (cgo_norm + 1e-10)
            elif cgo_norm > 1e-10:
                cgo_dxo_norm = np.linalg.norm(CGo * dxo)
                if cgo_dxo_norm > 1e-10:
                    bet = cg_norm / (cgo_dxo_norm + 1e-10)
                else:
                    bet = 0.5  # Default value
            else:
                bet = 0.5  # Default value
            
            # Check for NaN in momentum parameter
            if not np.isfinite(bet):
                logger.warning(f"NaN/inf in momentum parameter bet: {bet}, using default 0.5")
                bet = 0.5
            
            MPC_time = time.time() - start_time
        
        # Debug: log final result
        u_prev = other.get('u_prev', self._compute_basal())
        final_cost = self._mainfun(xd, x, Un, DT, NP, other)
        
        # Check for NaN in final result
        if not np.all(np.isfinite(Un)):
            logger.error(f"NaN/inf in final optimization result: Un={Un}")
            # Fallback to zero change
            Un = np.array([0.0])
        
        u_final_abs = u_prev + Un[0]
        logger.debug(f"NMPC optimization end: iterations={stop}, ΔU_final={Un[0]:.6f}, "
                    f"U_final_abs={u_final_abs:.6f}, final_cost={final_cost:.2f}, "
                    f"converged={'yes' if np.linalg.norm(dx, 2) <= acc else 'no'}")
        
        return Un
    
    def _optimize_multi_start(self, x, xd, u_old, DT, NP, maxiteration, alfa, acc, other, max_time):
        """
        Multi-start optimization with random and parallel starting points.
        
        This heuristic approach helps escape local minima by:
        1. Using warm start (previous solution)
        2. Generating random starting points around the warm start
        3. Running optimization from each starting point
        4. Selecting the best solution
        
        Parameters
        ----------
        x : np.ndarray
            Current patient state (13-dimensional)
        xd : np.ndarray
            Desired/target state
        u_old : np.ndarray
            Previous control input (warm start)
        DT : float
            Time step (minutes)
        NP : int
            Prediction horizon steps
        maxiteration : int
            Maximum optimization iterations per start
        alfa : float
            Learning rate
        acc : float
            Minimum accuracy/convergence tolerance
        other : dict
            Additional parameters (meal, patient_params, etc.)
        max_time : float
            Maximum computation time (seconds) - divided among starts
        
        Returns
        -------
        U_best : np.ndarray
            Best optimized control input across all starting points
        """
        if not self.use_multi_start:
            # Fall back to single-start optimization
            return self._optimize(x, xd, u_old, DT, NP, maxiteration, alfa, acc, other, max_time)
        
        u_prev = other.get('u_prev', self._compute_basal())
        current_bg_approx = x[3] * self._get_param('Vg', 1.0) if len(x) > 3 else 140.0
        
        # Determine adaptive ΔU bounds for generating starting points
        # Updated: delta_u_max = 1.0, delta_u_min = -1.0 for all cases
        if current_bg_approx > self.bg_max:
            delta_u_max = 1.0
            delta_u_min = -1.0
        elif current_bg_approx < self.bg_min:
            delta_u_max = 1.0
            delta_u_min = -1.0
        else:
            delta_u_max = 1.0
            delta_u_min = -1.0
        
        # Generate starting points
        starting_points = []
        
        # 1. Warm start (previous solution)
        starting_points.append({
            'delta_u': u_old.copy(),
            'name': 'warm_start'
        })
        
        # 2. Random starting points
        num_random = self.num_starting_points - 1  # Subtract warm start
        for i in range(num_random):
            # Generate random starting point within bounds
            if self.start_point_spread > 0:
                # Random point around warm start
                spread = (delta_u_max - delta_u_min) * self.start_point_spread
                random_delta = u_old[0] + np.random.uniform(-spread, spread)
                random_delta = np.clip(random_delta, delta_u_min, delta_u_max)
            else:
                # Uniform random across entire range
                random_delta = np.random.uniform(delta_u_min, delta_u_max)
            
            starting_points.append({
                'delta_u': np.array([random_delta]),
                'name': f'random_start_{i+1}'
            })
        
        # Time budget per start
        time_per_start = max_time / len(starting_points) if len(starting_points) > 0 else max_time
        
        # Run optimizations
        results = []
        
        if self.parallel_starts:
            # Parallel execution (requires multiprocessing)
            try:
                from multiprocessing import Pool, cpu_count
                import functools
                
                # Prepare arguments for parallel execution
                optimize_args = []
                for start in starting_points:
                    optimize_args.append((
                        x, xd, start['delta_u'], DT, NP,
                        maxiteration, alfa, acc, other, time_per_start
                    ))
                
                # Run in parallel (limit to CPU count)
                num_workers = min(len(starting_points), cpu_count())
                # Note: multiprocessing requires pickling, which may not work with all objects
                # For now, fall back to sequential if parallel fails
                try:
                    from pickle import PicklingError
                    with Pool(processes=num_workers) as pool:
                        # Map arguments to wrapper
                        solutions = pool.map(self._optimize_single_start_wrapper, optimize_args)
                    
                    # Collect results
                    for i, (start, solution) in enumerate(zip(starting_points, solutions)):
                        if solution is not None and np.all(np.isfinite(solution)):
                            cost = self._mainfun(xd, x, solution, DT, NP, other)
                            if np.isfinite(cost):
                                results.append({
                                    'start': start['name'],
                                    'delta_u': solution,
                                    'cost': cost
                                })
                except (PicklingError, AttributeError, Exception) as e:
                    logger.warning(f"Parallel execution not possible: {e}, using sequential")
                    self.parallel_starts = False
            except Exception as e:
                logger.warning(f"Parallel optimization failed: {e}, falling back to sequential")
                self.parallel_starts = False
        
        if not self.parallel_starts:
            # Sequential execution
            for start in starting_points:
                try:
                    solution = self._optimize(
                        x, xd, start['delta_u'], DT, NP,
                        maxiteration, alfa, acc, other, time_per_start
                    )
                    
                    if solution is not None and np.all(np.isfinite(solution)):
                        cost = self._mainfun(xd, x, solution, DT, NP, other)
                        results.append({
                            'start': start['name'],
                            'delta_u': solution,
                            'cost': cost
                        })
                except Exception as e:
                    logger.warning(f"Optimization from {start['name']} failed: {e}")
                    continue
        
        # Select best solution (lowest cost)
        if len(results) == 0:
            logger.warning("All multi-start optimizations failed, using warm start")
            return u_old.copy()
        
        best_result = min(results, key=lambda r: r['cost'])
        logger.debug(f"Multi-start: {len(results)}/{len(starting_points)} converged, "
                    f"best from {best_result['start']} with cost {best_result['cost']:.2f}")
        
        return best_result['delta_u']
    
    def _optimize_single_start_wrapper(self, args):
        """Wrapper for parallel execution."""
        x, xd, u_old, DT, NP, maxiteration, alfa, acc, other, max_time = args
        try:
            return self._optimize(x, xd, u_old, DT, NP, maxiteration, alfa, acc, other, max_time)
        except Exception as e:
            logger.warning(f"Optimization failed in parallel: {e}")
            return None
    
    def _mainfun(self, xd, x, delta_u, DelT, NP, other):
        """
        Main objective function for NMPC with comprehensive, continuous cost components.
        
        This cost function is designed to be:
        - Continuous and differentiable (smooth transitions)
        - Parameterized for RL optimization
        - Based on MPC best practices
        
        Cost Components:
        ---------------
        1. Tracking cost: Quadratic error from target BG
        2. Control effort: Penalty on rate of change (ΔU) with asymmetry
        3. Barrier function: Smooth CBF penalty for safety bounds
        4. Zone penalties: Different penalties for hypo/normal/hyper zones
        5. Predictive CBF: Context-aware control cost adjustment
        6. Insulin rate constraints: Smooth penalty for bound violations
        7. Rate of change constraints: Adaptive, smooth ΔU limits
        8. Terminal tracking: Final state tracking cost
        9. Terminal barrier: Final state safety penalty
        10. Terminal zone: Final state zone penalty
        
        All functions use smooth sigmoid transitions for continuity.
        
        Parameters
        ----------
        xd : np.ndarray
            Desired/target state
        x : np.ndarray
            Current state
        delta_u : np.ndarray
            Change in control input (ΔU = U - U_prev)
        DelT : float
            Time step
        NP : int
            Prediction horizon steps
        other : dict
            Additional parameters (includes 'u_prev' for absolute insulin calculation)
        
        Returns
        -------
        J : float
            Objective function value (cost) - continuous and differentiable
        """
        J = 0
        z = np.zeros((len(x), NP + 1))
        out = np.zeros((len(x) + 17, NP + 1))  # Extra space for additional outputs
        z[:, 0] = x.copy()
        dz0 = np.zeros(len(x))
        
        # Get previous insulin rate for ΔU to U conversion
        u_prev = other.get('u_prev', self._compute_basal())
        
        # Check for NaN/inf in inputs
        if not np.isfinite(delta_u[0]):
            logger.error(f"NaN/inf in delta_u: {delta_u[0]}, using zero")
            delta_u = np.array([0.0])
        if not np.isfinite(u_prev):
            logger.error(f"NaN/inf in u_prev: {u_prev}, using basal")
            u_prev = self._compute_basal()
        
        # Convert ΔU to absolute U: U = U_prev + ΔU
        u_absolute = u_prev + delta_u[0]
        
        # Check for NaN in conversion
        if not np.isfinite(u_absolute):
            logger.error(f"NaN in u_absolute calculation: u_prev={u_prev}, delta_u={delta_u[0]}")
            u_absolute = u_prev  # Fallback to previous value
        
        # Clip absolute insulin to bounds
        u_absolute = np.clip(u_absolute, self.insulin_min, self.insulin_max)
        
        # Create u array for patient model (needs absolute insulin)
        u_for_model = np.array([u_absolute])
        
        # ODE time step (should be smaller than DelT for accurate integration)
        ode_dt = self.ode_time_step
        # Number of ODE sub-steps per prediction step
        num_ode_steps = max(1, int(np.ceil(DelT / ode_dt)))
        # Actual ODE time step (may be slightly adjusted to fit exactly into DelT)
        actual_ode_dt = DelT / num_ode_steps
        
        # Predict forward over horizon
        for i in range(NP):
            # Integrate ODE over DelT using smaller ode_time_step increments
            z_current = z[:, i].copy()
            
            for ode_step in range(num_ode_steps):
                # Predict one ODE step using patient model (use absolute insulin)
                out_temp, dz = self._patient_model_step(z_current, u_for_model, dz0, other)
                
                # Check for NaN/inf in patient model output
                if not np.all(np.isfinite(dz)):
                    logger.error(f"NaN/inf in patient model derivative at step {i+1}, ode_step {ode_step}")
                    logger.error(f"  State: {z_current}")
                    logger.error(f"  Insulin: {u_for_model[0]}")
                    logger.error(f"  dz: {dz}")
                    # Use zero derivative as fallback
                    dz = np.nan_to_num(dz, nan=0.0, posinf=0.0, neginf=0.0)
                
                # Update state using smaller ODE time step
                z_current = z_current + dz * actual_ode_dt
                
                # Check for NaN in state update
                if not np.all(np.isfinite(z_current)):
                    logger.error(f"NaN/inf in state update at step {i+1}, ode_step {ode_step}")
                    z_current = np.nan_to_num(z_current, nan=z[:, i], posinf=z[:, i], neginf=z[:, i])
            
            # Store final state after integrating over DelT
            z[:, i+1] = z_current
            
            # Store output for the final state
            out[:, i+1], _ = self._patient_model_step(z[:, i+1], u_for_model, dz0, other)
            
            x_pred = z[:, i+1]
            
            # Compute cost: tracking error + control cost
            # Original: J=J+1*sqrt((xd(1:2)-x(1:2))'*((xd(1:2)-x(1:2)) ) + ...)
            # Adapted for glucose: track BG (state[3]) and minimize ΔU (change in insulin)
            
            # Get blood glucose from state (convert from mg/kg to mg/dL)
            Vg = self._get_param('Vg', 1.0)
            bg_pred = x_pred[3] * Vg  # Blood glucose in mg/dL
            
            # Check for NaN in predicted BG
            if not np.isfinite(bg_pred):
                logger.error(f"NaN/inf in bg_pred at step {i+1}: x_pred[3]={x_pred[3]}, Vg={Vg}")
                bg_pred = self.target_bg  # Fallback to target
            
            bg_target = xd[3] * Vg if len(xd) > 3 else self.target_bg
            if not np.isfinite(bg_target):
                bg_target = self.target_bg
            
            # ========== COST FUNCTION COMPONENTS (All Continuous) ==========
            
            # 1. Tracking cost: Quadratic tracking error
            tracking_error = (bg_pred - bg_target)**2
            tracking_cost = self.q_weight * tracking_error
            
            # 2. Control effort cost: Penalize rate of change (ΔU)
            # Asymmetric penalty: increases penalized more than decreases
            if delta_u[0] > 0:
                # Penalize increases more strongly (prevents over-insulinization)
                control_cost = self.r_delta_weight * self.delta_u_asymmetry * (delta_u[0]**2)
            else:
                # Penalize decreases less (allows reduction when needed)
                control_cost = self.r_delta_weight * (delta_u[0]**2)
            
            # 3. Smooth barrier function penalty (continuous)
            barrier_value = self._glucose_barrier_function(bg_pred)
            barrier_cost = self.barrier_weight * (barrier_value**2)
            
            # 4. Zone-based penalty (continuous with smooth transitions)
            zone_penalty = self._zone_penalty_function(bg_pred)
            
            # 5. Predictive CBF penalty: Context-aware control cost
            # Adjust control cost based on predicted BG zone
            bg_zone_factor = 1.0
            alpha = self.zone_transition_smoothness
            
            # Hypoglycemia zone: Strong penalty for increasing insulin
            hypo_factor = 0.5 * (1 + np.tanh(alpha * (self.bg_min - bg_pred)))
            if delta_u[0] > 0:  # Increasing insulin when hypoglycemic is dangerous
                bg_zone_factor += hypo_factor * 10.0
            
            # Hyperglycemia zone: Moderate penalty for decreasing insulin
            hyper_factor = 0.5 * (1 + np.tanh(alpha * (bg_pred - self.bg_max)))
            if delta_u[0] < 0:  # Decreasing insulin when hyperglycemic
                bg_zone_factor += hyper_factor * 2.0
            
            # Apply zone factor to control cost
            control_cost *= bg_zone_factor
            
            # Total step cost
            step_cost = tracking_cost + control_cost + barrier_cost + zone_penalty
            
            # Check for NaN in cost components
            if not np.isfinite(step_cost):
                logger.error(f"NaN/inf in step_cost at step {i+1}: tracking={tracking_error}, "
                           f"control={control_cost}, barrier={barrier_cost}")
                step_cost = 1e6  # Large penalty for invalid cost
            
            J += step_cost
            
            # Debug: log first few prediction steps
            if i < 3:
                logger.debug(f"Prediction step {i+1}: BG_pred={bg_pred:.2f}, ΔU={delta_u[0]:.6f}, "
                           f"U_abs={u_absolute:.6f}, tracking={tracking_error:.2f}, control={control_cost:.4f}, "
                           f"barrier={barrier_cost:.4f}, step_cost={step_cost:.4f}")
            
            dz0 = dz.copy()
        
        # ========== CONSTRAINT PENALTIES (Continuous) ==========
        
        # 6. Insulin rate constraint violation (smooth penalty)
        u_absolute = u_prev + delta_u[0]
        # Smooth penalty for exceeding bounds (using smooth approximation)
        alpha_constraint = 10.0  # Sharp transition for constraints
        if u_absolute > self.insulin_max:
            violation = u_absolute - self.insulin_max
            # Smooth penalty: sigmoid-weighted quadratic
            penalty_factor = 0.5 * (1 + np.tanh(alpha_constraint * violation))
            J += self.insulin_rate_penalty_weight * penalty_factor * (violation**2)
        elif u_absolute < self.insulin_min:
            violation = self.insulin_min - u_absolute
            penalty_factor = 0.5 * (1 + np.tanh(alpha_constraint * violation))
            J += self.insulin_rate_penalty_weight * penalty_factor * (violation**2)
        
        # 7. Rate of change constraint (smooth, adaptive)
        Vg = self._get_param('Vg', 1.0)
        bg_final = z[3, -1] * Vg
        
        # Adaptive ΔU bounds based on final predicted BG (smooth transitions)
        # Updated: delta_u_max = 1.0 for all cases
        alpha_adaptive = 5.0
        # Hyperglycemia: allow larger increases
        hyper_factor = 0.5 * (1 + np.tanh(alpha_adaptive * (bg_final - self.bg_max)))
        delta_u_max_hyper = 1.0
        
        # Hypoglycemia: allow changes (but should decrease)
        hypo_factor = 0.5 * (1 + np.tanh(alpha_adaptive * (self.bg_min - bg_final)))
        delta_u_max_hypo = 1.0
        
        # Normal range: allow changes
        normal_factor = 1.0 - hyper_factor - hypo_factor
        delta_u_max_normal = 1.0
        
        # Weighted average of bounds (smooth transition) - all 1.0 now
        delta_u_max = 1.0
        
        # Smooth penalty for excessive rate of change
        delta_u_violation = max(0, abs(delta_u[0]) - delta_u_max)
        if delta_u_violation > 0:
            penalty_factor = 0.5 * (1 + np.tanh(alpha_constraint * delta_u_violation))
            J += self.insulin_rate_penalty_weight * penalty_factor * (delta_u_violation**2)
        
        # ========== TERMINAL COST (Continuous) ==========
        
        # 8. Terminal state tracking cost
        bg_target = xd[3] * Vg if len(xd) > 3 else self.target_bg
        terminal_tracking_error = (bg_final - bg_target)**2
        terminal_cost = self.q_terminal_weight * terminal_tracking_error
        J += terminal_cost
        
        # 9. Terminal barrier function penalty (smooth)
        terminal_barrier = self._glucose_barrier_function(bg_final)
        terminal_barrier_cost = self.barrier_weight * (terminal_barrier**2)
        J += terminal_barrier_cost
        
        # 10. Terminal zone penalty (smooth)
        terminal_zone_penalty = self._zone_penalty_function(bg_final)
        J += terminal_zone_penalty
        
        # Final check for NaN in total cost
        if not np.isfinite(J):
            logger.error(f"NaN/inf in total objective function J: {J}")
            logger.error(f"  Components: tracking_error, control_cost, barrier_cost, terminal_cost")
            J = 1e6  # Return large penalty for invalid cost
        
        return J
    
    def _patient_model_step(self, x, u, dz0, other):
        """
        Compute one step of patient model dynamics.
        
        This wraps the patient ODE model for prediction.
        
        Parameters
        ----------
        x : np.ndarray
            Current state (13-dimensional)
        u : np.ndarray
            Control input (insulin rate)
        dz0 : np.ndarray
            Previous state derivative (for continuity)
        other : dict
            Contains meal, patient_params, last_Qsto, last_foodtaken
        
        Returns
        -------
        out : np.ndarray
            Extended output (state + additional info)
        dz : np.ndarray
            State derivative dx/dt
        """
        from simglucose.patient.t1dpatient import Action as PatientAction
        
        # Prepare action for patient model
        insulin = float(u[0])  # U/min
        
        # Check for NaN/inf in insulin
        if not np.isfinite(insulin):
            logger.error(f"NaN/inf in insulin input to patient model: {insulin}")
            insulin = 0.0  # Fallback to zero insulin
        
        meal = other.get('meal', 0.0)  # g/min
        if not np.isfinite(meal):
            meal = 0.0
        
        action = PatientAction(insulin=insulin, CHO=meal)
        
        # Get patient parameters (should be pandas Series)
        params = other.get('patient_params', self.patient_params)
        if params is None:
            # Fallback: try to load from patient_name if available
            patient_name = other.get('patient_name')
            if patient_name:
                params = self._load_patient_params(patient_name)
            else:
                logger.error("No patient parameters available")
                # Return zero derivative as fallback
                return np.zeros(len(x) + 17), np.zeros(len(x))
        
        last_Qsto = other.get('last_Qsto', x[0] + x[1])
        last_foodtaken = other.get('last_foodtaken', 0)

        # Apply optional time-varying disturbance modifiers (stress/activity) if provided.
        # Format matches T1DPatient.step(param_mods=...):
        # - "<param>_mult": multiply (e.g., "kp1_mult": 1.2)
        # - "<param>_add": add (e.g., "Fsnc_add": 0.1)
        # - "<param>": set directly
        param_mods = other.get("param_mods", None)
        if param_mods and (not isinstance(params, dict)):
            try:
                params = params.copy()
                for k, v in dict(param_mods).items():
                    if v is None:
                        continue
                    if k.endswith("_mult"):
                        base = k[: -len("_mult")]
                        if base in params.index:
                            params[base] = float(params[base]) * float(v)
                    elif k.endswith("_add"):
                        base = k[: -len("_add")]
                        if base in params.index:
                            params[base] = float(params[base]) + float(v)
                    else:
                        if k in params.index:
                            params[k] = float(v)
            except Exception:
                pass
        
        # Check for NaN in state before patient model
        if not np.all(np.isfinite(x)):
            logger.error(f"NaN/inf in state before patient model: {x}")
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Compute state derivative using patient model
        t = 0  # Time doesn't matter for static evaluation
        dz = self._patient_ode_model(t, x, action, params, last_Qsto, last_foodtaken)
        
        # Check for NaN in patient model output
        if not np.all(np.isfinite(dz)):
            logger.error(f"NaN/inf in patient model output: dz={dz}")
            logger.error(f"  Inputs: x={x[:5]}, insulin={insulin}, meal={meal}")
            # Use zero derivative as fallback
            dz = np.nan_to_num(dz, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Extended output (for compatibility with original MATLAB code)
        out = np.zeros(len(x) + 17)
        out[:len(x)] = x
        out[len(x):] = 0  # Additional outputs (not used in glucose control)
        
        return out, dz
    
    def _patient_ode_model(self, t, x, action, params, last_Qsto, last_foodtaken):
        """
        Patient ODE model - wrapper around T1DPatient.model().
        
        This method provides access to the patient model for prediction.
        """
        # Import here to avoid circular imports
        from simglucose.patient.t1dpatient import T1DPatient
        
        # The patient model expects params to be a pandas Series
        # If we have a dict, we need to convert it or use the stored patient_params Series
        if isinstance(params, dict):
            # Use the stored patient_params (should be a Series)
            if self.patient_params is not None and not isinstance(self.patient_params, dict):
                params = self.patient_params
            else:
                # Fallback: create a minimal Series (this shouldn't happen in normal use)
                import pandas as pd
                logger.warning("Using fallback params structure")
                params = pd.Series(params)
        
        # Call the static model method
        dxdt = T1DPatient.model(t, x, action, params, last_Qsto, last_foodtaken)
        return dxdt
    
    def _glucose_barrier_function(self, G):
        """
        Smooth, continuous glucose barrier function.
        
        Uses smooth approximations (sigmoid-based) for continuous differentiability.
        This ensures the cost function is smooth for gradient-based optimization.
        
        Parameters
        ----------
        G : float
            Current glucose level (mg/dL)
        
        Returns
        -------
        J_G : float
            Barrier function value (continuous and differentiable)
        """
        # Smooth approximation using sigmoid functions for continuous transitions
        # Hyperglycemia penalty: smooth transition above bg_max
        alpha = self.zone_transition_smoothness
        hyper_penalty = (G - self.bg_max) * (0.5 * (1 + np.tanh(alpha * (G - self.bg_max))))
        
        # Hypoglycemia penalty: smooth transition below bg_min
        hypo_penalty = (G - self.bg_min) * (0.5 * (1 + np.tanh(alpha * (self.bg_min - G))))
        
        return hyper_penalty + hypo_penalty
    
    def _zone_penalty_function(self, G):
        """
        Zone-based penalty function with smooth transitions.
        
        Provides different penalty weights for different glucose zones:
        - Hypoglycemia zone (G < bg_min): Strong penalty
        - Normal zone (bg_min <= G <= bg_max): No penalty
        - Hyperglycemia zone (G > bg_max): Moderate penalty
        
        Uses smooth sigmoid transitions for continuity.
        
        Parameters
        ----------
        G : float
            Current glucose level (mg/dL)
        
        Returns
        -------
        penalty : float
            Zone-based penalty value (continuous)
        """
        alpha = self.zone_transition_smoothness
        
        # Hypoglycemia zone: smooth transition
        hypo_factor = 0.5 * (1 + np.tanh(alpha * (self.bg_min - G)))
        hypo_penalty = self.hypo_penalty_weight * hypo_factor * max(0, (self.bg_min - G)**2)
        
        # Hyperglycemia zone: smooth transition
        hyper_factor = 0.5 * (1 + np.tanh(alpha * (G - self.bg_max)))
        hyper_penalty = self.hyper_penalty_weight * hyper_factor * max(0, (G - self.bg_max)**2)
        
        return hypo_penalty + hyper_penalty
    
    def _safety_barrier_function(self, x, other, bound):
        """
        Safety barrier function (control barrier function).
        
        Converted from MATLAB stability_bound_cost() function (now renamed to safety_barrier_function).
        Implements control barrier functions to ensure glucose stays within safe bounds.
        Penalizes states that violate safety bounds.
        
        Parameters
        ----------
        x : np.ndarray
            Current state
        other : np.ndarray
            Additional outputs (not used in glucose version)
        bound : float
            Bound parameter (not used)
        
        Returns
        -------
        j : float
            Safety barrier function cost
        """
        # For glucose control, we check BG bounds
        Vg = self._get_param('Vg', 1.0)
        bg = x[3] * Vg  # Blood glucose in mg/dL
        
        # Use the glucose barrier function
        j = abs(self._glucose_barrier_function(bg))
        
        # Scale penalty (squared for stronger penalty)
        if j > 0:
            j = j**2
        
        return j
    
    def _dot_fun(self, X, n, fx, xd, x, DT, NP, other):
        """
        Compute gradient using finite differences.
        
        Converted from MATLAB dot_fun() function.
        
        Parameters
        ----------
        X : np.ndarray
            Current control input
        n : int
            Number of control variables
        fx : float
            Current objective value
        xd : np.ndarray
            Desired state
        x : np.ndarray
            Current state
        DT : float
            Time step
        NP : int
            Prediction horizon
        other : dict
            Additional parameters
        
        Returns
        -------
        dX : np.ndarray
            Gradient vector
        """
        eps = 1e-3  # Finite difference step size
        dX = np.zeros_like(X)
        
        for i in range(n):
            E = np.zeros_like(X)
            E[i] = 1
            fx_perturbed = self._mainfun(xd, x, X + eps * E, DT, NP, other)
            dX[i] = (1.0 / eps) * (fx_perturbed - fx)
        
        return dX
    
    def _satu(self, x, sat):
        """
        Saturation function.
        
        Converted from MATLAB satu() function.
        Limits value to [-sat, sat] range.
        
        Parameters
        ----------
        x : float
            Input value
        sat : float
            Saturation limit
        
        Returns
        -------
        y : float
            Saturated value
        """
        return np.sign(x) * min(sat, abs(x))
    
    def _get_param(self, param_name: str, default: float = 0.0) -> float:
        """
        Safely get a parameter from patient_params (handles both dict and Series).
        
        Parameters
        ----------
        param_name : str
            Name of the parameter
        default : float
            Default value if parameter not found
        
        Returns
        -------
        value : float
            Parameter value
        """
        if self.patient_params is None:
            return default
        
        if isinstance(self.patient_params, dict):
            return self.patient_params.get(param_name, default)
        else:
            # pandas Series
            return self.patient_params.get(param_name, default) if param_name in self.patient_params.index else default
    
    def _predict_glucose(self, 
                        initial_state: np.ndarray,
                        insulin_sequence: np.ndarray,
                        meal_sequence: np.ndarray,
                        horizon: int) -> np.ndarray:
        """
        Predict glucose trajectory using patient model.
        
        This method simulates the patient ODE model forward in time.
        Convert your MATLAB prediction function here.
        
        Parameters
        ----------
        initial_state : np.ndarray
            Initial 13-dimensional state vector
        insulin_sequence : np.ndarray
            Sequence of insulin inputs (U/min) over horizon
        meal_sequence : np.ndarray
            Sequence of meal/CHO inputs (g/min) over horizon
        horizon : int
            Prediction horizon in minutes
        
        Returns
        -------
        predicted_states : np.ndarray
            Predicted state trajectories (horizon x 13)
        """
        # TODO: Convert your MATLAB prediction function
        # 
        # This should integrate the patient ODE model:
        # - Use scipy.integrate.ode or similar
        # - Step through each time point in horizon
        # - Apply insulin and meal inputs at each step
        # - Return state trajectory
        
        # Placeholder: return zeros (replace with actual prediction)
        return np.zeros((horizon, 13))
    
    def _compute_objective(self,
                          predicted_bg: np.ndarray,
                          insulin_sequence: np.ndarray,
                          target_bg: float) -> float:
        """
        Compute NMPC objective function value.
        
        Convert your MATLAB objective function here.
        
        Parameters
        ----------
        predicted_bg : np.ndarray
            Predicted blood glucose over horizon
        insulin_sequence : np.ndarray
            Insulin control sequence
        target_bg : float
            Target blood glucose
        
        Returns
        -------
        cost : float
            Objective function value
        """
        # TODO: Convert your MATLAB objective function
        # 
        # Typical NMPC objective:
        # J = sum(q * (BG - target)^2 + r * insulin^2)
        # 
        # You may also include:
        # - Terminal cost
        # - Control barrier function penalties
        
        tracking_cost = self.q_weight * np.sum((predicted_bg - target_bg)**2)
        control_cost = self.r_weight * np.sum(insulin_sequence**2)
        return tracking_cost + control_cost
    
    def _compute_constraints(self,
                            predicted_bg: np.ndarray,
                            insulin_sequence: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Compute constraint values for NMPC optimization.
        
        Convert your MATLAB constraint functions here, including control
        barrier functions for safety.
        
        Parameters
        ----------
        predicted_bg : np.ndarray
            Predicted blood glucose over horizon
        insulin_sequence : np.ndarray
            Insulin control sequence
        
        Returns
        -------
        constraints : dict
            Dictionary of constraint arrays (for use with optimization solver)
        """
        # TODO: Convert your MATLAB constraint functions
        # 
        # Typical constraints:
        # - Safety bounds: bg_min <= BG <= bg_max
        # - Control bounds: 0 <= insulin <= insulin_max
        # - Control barrier function constraints for safety
        
        constraints = {
            'bg_lower': predicted_bg - self.bg_min,  # >= 0
            'bg_upper': self.bg_max - predicted_bg,  # >= 0
            'insulin_lower': insulin_sequence,  # >= 0
            'insulin_upper': 10.0 - insulin_sequence  # <= 10 U/min (example)
        }
        
        return constraints
    
    def _compute_basal(self) -> float:
        """
        Compute basal insulin rate based on patient parameters.
        
        Returns
        -------
        basal : float
            Basal insulin rate (U/min)
        """
        if self.patient_params is None:
            # Default basal if patient params not available
            return 0.02  # U/min
        
        u2ss = self._get_param('u2ss', 1.43)  # pmol/(L*kg)
        bw = self._get_param('BW', 57.0)  # kg
        basal = u2ss * bw / 6000  # Convert to U/min
        return basal
    
    def _fallback_action(self) -> Action:
        """
        Fallback action when NMPC solver fails.
        
        Returns safe basal insulin only.
        """
        basal = self._compute_basal()
        return Action(basal=basal, bolus=0.0)
    
    def _load_patient_params(self, patient_name: str):
        """
        Load patient-specific parameters.
        
        Parameters
        ----------
        patient_name : str
            Name of the patient (e.g., 'adolescent#001')
        
        Returns
        -------
        params : pandas.Series
            Patient parameters as a pandas Series (as expected by patient model)
        """
        import pandas as pd
        import pkg_resources
        
        patient_params_file = pkg_resources.resource_filename(
            'simglucose', 'params/vpatient_params.csv')
        patient_params_df = pd.read_csv(patient_params_file)
        
        params_row = patient_params_df[patient_params_df.Name == patient_name]
        if params_row.empty:
            logger.warning(f"Patient {patient_name} not found, using defaults")
            # Return default patient params if not found
            return patient_params_df.iloc[0]  # Use first patient as default
        
        # Return as pandas Series (as expected by patient model)
        params = params_row.iloc[0]
        return params
    
    def reset(self):
        """
        Reset controller state.
        """
        self.current_state = None
        self.last_action = None
        self.solver_initialized = False
        self.prediction_history = []
        self.optimization_history = []
        # Reset PID controller state
        if hasattr(self, 'pid_controller'):
            self.pid_controller.reset()
        # Note: Don't call super().reset() as base class raises NotImplementedError

