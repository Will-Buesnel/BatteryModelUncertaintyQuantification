""" Isothermal Battery Models. The scope for this dissertation is to start with no temperature, as it adds loads of dimensionality/
Models of differing rc pairs is however fair game, hence this file. """

from BatteryUncertaintyQuantification.BatteryModels.BaseModel import BaseModel
from typing import Callable
import jax.numpy as jnp
import diffrax
import tqdm
import time

class Thevenin2rc(BaseModel):

    state_names = ["soc", "v_rc1", "v_rc2"]
    required_attrs = [
            "max_capacity_As",
            "_ocv_interp",
            "_r0_interp",
            "_r1_interp",
            "_r2_interp",
            "_tau1_interp",
            "_tau2_interp",
            "_soc_ode",
            "_v_cell",
            "_ocv_interp",
        ]

    def simulate(self, current_func: Callable[[float], float] = lambda t: 0.0,  # default to no current
                y0: list = [1, 0, 0],
                max_capacity_Ah: float = 2.2, # Ah
                ambient_temp: float = 25, # deg
                t_max: float = 3600, # seconds
                max_step: float = 1.0, # seconds, change
                atol: float = 1e-6,
                rtol: float = 1e-3,
                t_eval: jnp.ndarray | None = None,
                pbar: bool = False,
                verbose: bool = False,
                slow: bool = False,
                max_steps=20000,
                throw = False
                ):
        """
        Integrate the ECM state [SOC, v_rc1, v_rc2] from t=0 to t_max.
        Temperature is held at ambient_temp here as without thermal coupling it is essentially isothermal.
        """
        if verbose:
            print("Starting simulation with parameters:")
            print(f"  max_capacity: {max_capacity_Ah}")
            print(f"  ambient_temp: {ambient_temp}")
            print(f"  t_max: {t_max}")
            print(f"  max_step: {max_step}")
            print(f"  atol: {atol}")
            print(f"  rtol: {rtol}")

        self.max_capacity_As = max_capacity_Ah * 3600 # Ah 
        T = ambient_temp  # placeholder until coupled model drives this

        rhs = self.rhs
        if pbar:
            progbar = tqdm.tqdm(total=t_max, unit="s", desc="Simulating")
            last_t = [0.0]  # mutable container so the closure can update it

            def rhs(t, y, *args):
                progbar.update(t - last_t[0])
                last_t[0] = t
                return self.rhs(t, y, args)

        try:

            saveat = diffrax.SaveAt(ts=t_eval)
            stepsize_controller = diffrax.PIDController(rtol=rtol, atol=atol)
            solver = diffrax.Kvaerno5()
            dt0 = 1e-4 # initial guess for difference between time steps.
            t0, t1 = 0, t_max

            def _vector_field(t, y, args):
            
                current_func, T = args
                return rhs(t, y, current_func, T, verbose=verbose, slow=slow)

            term = diffrax.ODETerm(_vector_field)

            sol = diffrax.diffeqsolve(
                term,
                solver,
                t0,
                t1,
                dt0,
                y0,
                args=(current_func, T),
                saveat=saveat,
                stepsize_controller=stepsize_controller,
                max_steps=max_steps,
                throw=throw
            )

        finally:
            if pbar == True:
                progbar.close()

        if throw and not sol.result == diffrax.RESULTS.successful:
            raise RuntimeError(f"Integration failed: {sol.result}")

        soc, v_rc1, v_rc2 = sol.ys # diffrax uses ys instead of y because it is funny.
        r0, r1, r2, c1, c2 = self.get_inter_params(soc, T)  # these are the final values at the end of the simulation, but we could also return them as arrays if needed.
        current = current_func(sol.ts)
        
        # v_cell does not appear in the state vectors therefore it can be calculated in a vectorised way after the simulation
        v_cell = self._v_cell(soc, T, current, r0, v_rc1, v_rc2)

        return {
            "t": sol.ts,
            "soc": soc,
            "v_oc": self._ocv_interp(soc, T),
            "v_rc1": v_rc1,
            "v_rc2": v_rc2,
            "v_cell": v_cell,
            "r0": r0, "r1": r1, "r2": r2,
            "c1": c1, "c2": c2,
            "current": current,
            "sol": sol,  # keep the dense_output object around for resampling if needed
        }
    

    def derivative(self, t, y, current: int, T: float, params: tuple, verbose: bool = False):
        state = self.unpack(y)

        soc, v_rc1, v_rc2 = state["soc"], state["v_rc1"], state["v_rc2"]
        r0, r1, r2, t1, t2 = params # unpack params.


        soc_dot = -self._soc_ode(current)
 
        v_rc1_dot = (current * r1 - v_rc1) / (t1)
        v_rc2_dot = (current * r2 - v_rc2) / (t2)

        if verbose:
            print(f"t={t:.2f}, soc={soc:.4f}, v_rc1={v_rc1:.4f}, v_rc2={v_rc2:.4f}, current={current:.4f}")
            print(f"r0={r0:.4f}, r1={r1:.4f}, r2={r2:.4f}, t1={t1:.4f}, t2={t2:.4f}")

            print(f"{soc_dot=:.4f}, {v_rc1_dot=:.4f}, {v_rc2_dot=:.4f}")

        return self.pack(soc=soc_dot, v_rc1=v_rc1_dot, v_rc2=v_rc2_dot)
    

    def rhs(self, t, y, current_func: Callable, T: float, verbose: bool = False, slow: bool = False):
        current = current_func(t)
        params = self.get_inter_params(self.unpack(y)["soc"], T, verbose)
        dydt = self.derivative(t, y, current, T, params, verbose)

        if slow:
            time.sleep(1)  # slow down the simulation for visualization purposes

        return dydt
    
    def get_inter_params(self, soc, T)-> tuple[float, float, float, float, float]:
        """Get the interpolated parameters r0, r1, r2, c1, c2 for the given soc and T."""
        # vectorised: soc, T can be scalars or arrays

        r0 = self._r0_interp(soc, T)
        r1 = self._r1_interp(soc, T)
        r2 = self._r2_interp(soc, T)
        t1 = self._tau1_interp(soc, T)
        t2 = self._tau2_interp(soc, T)
 
        return r0, r1, r2, t1, t2

    def _soc_ode(self, current):
        capacity_As = self.max_capacity_As 
        return current / capacity_As

    def _v_cell(self, soc, T, current, r0, v_rc1, v_rc2):
        voc = self._ocv_interp(soc, T)
        return voc - current * r0 - v_rc1 - v_rc2