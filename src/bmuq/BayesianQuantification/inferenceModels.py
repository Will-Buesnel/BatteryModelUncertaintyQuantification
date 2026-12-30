""" Code for inference models for Bayesian quantification of uncertainty in battery models.

At the moment I am only planing on implementing Elliptical Slice Sampling (Murray et al 2011) and a Hamiltonian MCMC sampler.
Both need to use JAX and will follow the same API as the BlacjkJAX Samplers so I can easily swap them out at a later date.

These samplers do already exist in BlackJAX but, unfortunately, I think there is a lot of value in implementing the samplers myself to help understand their logic
Will also hopefully come in useful for Vivas. At least I can check that my code works the same as the BlackJax implementations however. """

import jax
import jax.numpy as jnp
from typing import Callable

class EllipticalSliceSampler:
    def __init__(self, prior_mean, prior_cov, loglik: Callable, _key):
        self.prior_mean = prior_mean
        self.prior_cov = prior_cov
        self.loglik = loglik

        self._dim = len(prior_mean) # dimensionality of parameter space?
        self._chol = jnp.linalg.cholesky(prior_cov) 
        self._key = _key
        self._state_f = self._chol @ jax.random.normal(self._key, shape=self._dim) + prior_mean # assign intial state
        # idk if above would stay or not in an actual implementation?

        self._iter_count = 0
        self.logliks = []

    def trial_sample(self, loop_key, max_iter=1000, debug = False, logy=None): # this is the new and improved method which is still a Markov Chain
        # usually there is just one nu value.
        f = self._state_f
        # change the key between samples
        next_loop_key, nu_key, u_key, theta_key = jax.random.split(loop_key,4) # need to split keys. 
        
        # 1. Choose ellipse:
        nu = self._chol @ jax.random.normal(nu_key, self._dim)

        # 2. Loglik threshold:
        u = jax.random.uniform(key=u_key, minval=0, maxval=1)
        if logy == None:
            logy = self.loglik(f) + jnp.log(u) # there might be a question about this

        # 3. Draw an initial proposal, also defining a bracket.
        theta = jax.random.uniform(key=theta_key, minval=0, maxval=jnp.pi*2)
        theta_min, theta_max = theta - jnp.pi*2, theta

        # 4.
        state_f_dash = self._state_f * jnp.cos(theta) + nu * jnp.sin(theta)

        # 5.
        for _ in range(max_iter): # iter count so I don't accidentally blow up the computer.
            if self.loglik(state_f_dash) > logy:
                self._state_f = state_f_dash
                
                if debug == True :

                    return next_loop_key, theta_min, theta_max, theta, nu, self.loglik(self._state_f), logy
                #print(f"converged in {i} timesteps")
                self.logliks.append(self.loglik(self._state_f))    
                return next_loop_key
            
            # shrink the bracket and try a new point.
         
            if theta < 0:
                theta_min = theta
            else:
                theta_max = theta
            # initialise a new key for the next draw.
            loop_key, theta_key = jax.random.split(loop_key)
            theta = jax.random.uniform(key=theta_key, minval=theta_min, maxval=theta_max)
            state_f_dash = self._state_f * jnp.cos(theta) + nu * jnp.sin(theta)
            # GoTo 4.
    

        self._state_f = state_f_dash
        print("Warning! Error occurred: Slice shrinkage did not converge")
        if debug == True :
        
            return next_loop_key, theta_min, theta_max, theta, nu, self.loglik(self._state_f), logy
        self.logliks.append(self.loglik(self._state_f))    
        return next_loop_key


    def sample(self,
               n_samples: int,
               burn_in: int,
               key: int
               ):
            """Number of samples should include the burn in aswell.
              i.e for 500 burn in, 500 saved samples afterward choose n_samples = 1000, burn in = 500"""   
            samples = []
            loop_key = key
            for i in range(n_samples):
                # if i % 5 == 0:
                #     print(f"{i=}") # just to keep track of where you are in the process. # this is a debug step.
                loop_key = self.trial_sample(loop_key=loop_key)
                if i >= burn_in:
                    samples.append(self._state_f)
            return jnp.stack(samples)
    
