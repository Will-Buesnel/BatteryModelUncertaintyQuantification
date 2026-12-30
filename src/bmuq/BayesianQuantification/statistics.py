""" Code for any statistical functions I use. """
import jax.numpy as jnp

def matern_52(X, X_dash, ell): 
    """This is a function for forwarding a matern kernel on data.

    # this also might actually be wrong
    nu controls smoothness.
    X: (n,) or (n,d) array
    X' (m,) or (m,d) array 
    will produce an output of shape (n,m)

    This is only a 1d implementation, but it can be extended to more dimensions if need be.   
    """

    # compare every point in X against X' to see how much of an interaction there is between points.
    r = jnp.abs(X[:, None] - X_dash[None, :]) # r is |X-X'|. Gp for machine learning. page 80.
    # broadcasting as above allows us to compare every element in X to every element in Xdash
    return (1+(jnp.sqrt(5)*r)/ell + (5*r**2)/3*ell**2)*jnp.exp(-(jnp.sqrt(5)*r)/ell) # this is also from gp for machine learning.
