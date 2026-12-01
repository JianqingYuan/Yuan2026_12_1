"""Exterior Reissner--Nordström orbits of a neutral, timelike test particle.

Input is in the numerical units of the orbit fit (c = G0 = 1).
Coordinates are equatorial Cartesian positions, time is RN coordinate time,
and the signed apsidal advance is in radians per radial cycle.
"""

from math import copysign, cos, isfinite, pi, sqrt

import numpy as np
from scipy.integrate import odeint, quad, solve_ivp
from scipy.optimize import brentq


PARAMETERS = ("M", "q", "rho0", "drho_dt0", "phi0", "dphi_dt0")
_EPS = np.finfo(float).eps


class RNOrbit:
    """A plane RN orbit at fixed observation epochs.

    theta maps PARAMETERS to (mass, |Q|/M, initial areal radius,
    coordinate radial velocity, angle, coordinate angular velocity).
    Predictions are shaped (number of epochs, 2) in input order.
    The angles and angular velocities use radians.
    """

    def __init__(self, times, initial_time=0.0, *, rtol=3e-12, atol=3e-13,
                 max_step=np.inf, method="LSODA", inner_stop_radius=None,
                 outer_stop_radius=None, automatic_horizon_factor=None):
        self.times = np.array(times, dtype=float, copy=True)
        self.initial_time = float(initial_time)
        if (self.times.ndim != 1 or not len(self.times)
                or not np.all(np.isfinite(self.times)) or not isfinite(self.initial_time)):
            raise ValueError("observation times and initial epoch must be finite")
        if np.any(np.diff(self.times) <= 0) or self.times[0] < self.initial_time:
            raise ValueError("epochs must increase strictly from or after initial_time")
        self.rtol, self.atol, self.max_step = map(float, (rtol, atol, max_step))
        if (not isfinite(self.rtol) or not isfinite(self.atol) or self.rtol <= 0
                or self.atol <= 0 or not self.max_step > 0):
            raise ValueError("integration tolerances and maximum step must be positive")
        self.method = method
        if method not in ("LSODA", "DOP853"):
            raise ValueError("method must be LSODA or DOP853")
        for radius in (inner_stop_radius, outer_stop_radius):
            if radius is not None and (not isfinite(radius) or radius <= 0):
                raise ValueError("stop radii must be positive and finite")
        if (inner_stop_radius is not None and outer_stop_radius is not None
                and inner_stop_radius >= outer_stop_radius):
            raise ValueError("inner_stop_radius must be less than outer_stop_radius")
        if automatic_horizon_factor is not None and (
                not isfinite(automatic_horizon_factor) or automatic_horizon_factor <= 1):
            raise ValueError("automatic_horizon_factor must exceed 1")
        self.inner_stop_radius = inner_stop_radius
        self.outer_stop_radius = outer_stop_radius
        self.automatic_horizon_factor = automatic_horizon_factor

    @staticmethod
    def _initial(theta):
        m, q, r, v, phi, omega = (float(theta[name]) for name in PARAMETERS)
        if (not all(map(isfinite, (m, q, r, v, phi, omega)))
                or m <= 0 or not 0 <= q <= 1):
            raise ValueError("RN requires finite parameters, M > 0 and 0 <= q <= 1")
        horizon = m * (1.0 + sqrt((1.0 - q) * (1.0 + q)))
        if r <= horizon:
            raise ValueError("initial position must be outside the RN outer horizon")
        u = m/r
        f = 1.0 - 2.0*u + q*q*u*u
        norm = f - v*v/f - (r*omega)**2
        if norm <= 0:
            raise ValueError("initial coordinate velocity is not timelike")
        return m, q, r, v, phi, omega, f, norm, horizon

    def predict(self, theta):
        """Propagate the coordinate-time geodesic to the observed epochs."""
        m, q, r0, v0, phi0, omega0, f0, norm, horizon = self._initial(theta)
        angular_ratio = r0*r0*omega0/f0  # conserved L/E
        inner, outer = self.inner_stop_radius, self.outer_stop_radius
        if inner is None and self.automatic_horizon_factor is not None:
            inner = horizon*self.automatic_horizon_factor
        if (inner is not None and r0 <= inner) or (outer is not None and r0 >= outer):
            raise ValueError("initial radius lies outside the configured stop radii")

        def stop_event(boundary, direction):
            def event(t, state):
                return state[0] - boundary
            event.direction = direction
            event.terminal = True
            return event

        events = []
        for boundary, direction in ((inner, -1), (outer, 1)):
            if boundary is None:
                continue
            # If any radius on the way to this stop has E^2 < V, the geodesic
            # cannot reach it. Otherwise monitor a continuous solver event.
            radii = np.geomspace(r0, boundary, 16)[1:]
            u = m/radii
            potential = (1-2*u+(q*u)**2) * (norm + (r0*r0*omega0/radii)**2)
            if not np.any(potential > f0*f0*(1 + 64*_EPS)):
                events.append(stop_event(boundary, direction))

        def rhs(t, state):
            r, v, _phi = state
            if r <= horizon:
                raise ValueError("trial orbit reached the outer horizon")
            u = m/r
            f = 1.0 - 2.0*u + (q*u)**2
            df = 2.0*u*(1.0 - q*q*u)/r
            omega = angular_ratio*f/(r*r)
            acceleration = -0.5*f*df + 1.5*(df/f)*v*v + r*f*omega*omega
            return v, acceleration, omega

        start = (r0, v0, phi0)
        if self.times[-1] == self.initial_time:
            states = np.array([start])
        elif self.method == "LSODA" and not events:
            # odeint at requested epochs avoids a Python dense-output interpolator.
            prepend = self.times[0] > self.initial_time
            times = np.r_[self.initial_time, self.times] if prepend else self.times
            states, info = odeint(rhs, start, times, tfirst=True, full_output=True,
                                  rtol=self.rtol, atol=self.atol, mxstep=10000,
                                  hmax=0.0 if np.isinf(self.max_step) else self.max_step)
            if info["message"] != "Integration successful.":
                raise ValueError(f"RN orbit integration failed: {info['message']}")
            if prepend:
                states = states[1:]
        else:
            sol = solve_ivp(rhs, (self.initial_time, self.times[-1]), start,
                            t_eval=self.times, method=self.method, rtol=self.rtol,
                            atol=self.atol, max_step=self.max_step, events=events)
            if not sol.success:
                raise ValueError(f"RN orbit integration failed: {sol.message}")
            if sol.status == 1 and sol.t_events and any(t.size and t[0] < self.times[-1]
                                                        for t in sol.t_events):
                raise ValueError("RN orbit reached a stop radius before the last observation")
            states = sol.y.T
        r, phi = states[:, 0], states[:, 2]
        if not np.all(np.isfinite(states)) or np.any(r <= horizon):
            raise ValueError("invalid RN orbit coordinates")
        return np.column_stack((r*np.cos(phi), r*np.sin(phi)))

    def advance_from_pericentres(self, theta):
        """Measure signed advance between two successive proper-time pericentres.

        Integrates the radial acceleration directly, without the turning roots
        or quadrature in advance(). The diagnostic extends past the observation
        window when necessary. A circular or unresolved cycle raises ValueError.
        """
        m, q, r, v, _, omega, f, norm, horizon = self._initial(theta)
        u = m/r
        # b=1-E², evaluated without cancellation for weak-field orbits. Use
        # a=M/b to set x=r/a and s=tau/sqrt(a³/M). The Newtonian radial period
        # is then about 2*pi regardless of the physical orbital size.
        b = (f*u*(2-q*q*u) - v*v/f - (r*omega)**2)/norm
        if not 0 < b < 1 or omega == 0:
            raise ValueError("two pericentres require a bound non-radial orbit")
        x0 = b/u
        v0 = v/sqrt(norm*b)
        ell = (r*omega/u)*sqrt(b/norm)  # L/sqrt(M*a), with orientation
        ell2 = ell*ell
        x_horizon = (horizon/m)*b

        def forces(x):
            # From d²r/dtau² = -0.5*d[A*(1+L²/r²)]/dr in areal radius.
            ux = b/x
            ax = 1 - 2*ux + (q*ux)**2
            gravity = (1-q*q*ux)*(1+b*ell2/x**2)
            outward = ax*ell2/x
            return gravity, outward

        gravity, outward = forces(x0)
        if abs(v0) <= 64*_EPS and abs(outward-gravity) <= 64*_EPS*(abs(gravity)+abs(outward)):
            raise ValueError("circular orbit has no resolved pericentre events")

        def rhs(s, state):
            x, speed, phase = state
            if x <= 0:
                raise ValueError("pericentre integration reached a nonpositive radius")
            gravity, outward = forces(x)
            return speed, (outward-gravity)/x**2, ell/x**2

        def pericentre(s, state):
            return state[1]  # radial speed changes from inward to outward
        pericentre.direction = 1

        def outer_horizon(s, state):
            return state[0]-x_horizon
        outer_horizon.direction = -1
        outer_horizon.terminal = True

        # Accumulate phase from zero to avoid subtracting a large initial
        # orientation. Finite search budget makes an unresolved cycle explicit.
        state = (x0, v0, 0.)
        first_time = first_phase = None
        for block in range(16):
            start = 2*pi*block
            sol = solve_ivp(rhs, (start, 2*pi*(block+1)), state, method="DOP853",
                            rtol=3e-13, atol=8e-15, max_step=0.12,
                            events=(pericentre, outer_horizon))
            if not sol.success:
                raise ValueError(f"pericentre integration failed: {sol.message}")
            for when, event_state in zip(sol.t_events[0], sol.y_events[0]):
                if first_time is None:
                    first_time, first_phase = when, event_state[2]
                elif when > first_time + 64*_EPS*max(1., abs(first_time)):
                    return float(event_state[2]-first_phase-copysign(2*pi, ell))
            if sol.t_events[1].size:
                raise ValueError("trajectory reached the horizon before two pericentres")
            state = sol.y[:, -1]
        raise ValueError("two successive pericentres were not resolved within the integration budget")

    def advance(self, theta):
        """Integrate the bound eccentric orbit between its two radial turns.

        u=M/r obeys (du/dphi)^2=P(u). Locate the roots bracketing
        the initial radius within the outer bound orbit's potential well.
        Factoring both endpoint zeros allows a smooth anomaly integral
        even when starting at a turning point.
        """
        m, q, r, v, _, omega, f, norm, horizon = self._initial(theta)
        u0 = m/r
        ell = r*r*omega/(m*sqrt(norm))  # signed L/M
        if ell == 0:
            raise ValueError("a radial orbit has no periapsis advance")
        q2 = q*q
        # E^2-1 rewritten without subtracting two almost equal energies.
        em1 = (f*u0*(-2.0 + q2*u0) + v*v/f + (r*omega)**2)/norm
        if em1 >= 0:
            raise ValueError("a bound radial cycle requires E^2 < 1")
        inv_l2 = 1.0/(ell*ell)
        k = 1.0 + q2*inv_l2
        const = em1*inv_l2
        linear = 2.0*inv_l2

        def radial(u):
            return (((-q2*u + 2.0)*u - k)*u + linear)*u + const

        def derivative(u):
            return ((-4.0*q2*u + 6.0)*u - 2.0*k)*u + linear

        def root(fun, low, high):
            return brentq(fun, low, high, xtol=np.finfo(float).tiny, rtol=8*_EPS)

        # Bracket P' by the zeros of P''. This also handles q=0 and
        # nearly zero q without computing ill-conditioned quartic roots.
        u_h = m/horizon
        split = [0.0, u_h]
        disc = 9.0 - 6.0*q2*k
        if disc > 0:
            small = k/(3.0 + sqrt(disc))
            large = (3.0 + sqrt(disc))/(6.0*q2) if q2 else np.inf
            split.extend(x for x in (small, large) if 0 < x < u_h)
        split.sort()
        extrema = []
        for left, right in zip(split[:-1], split[1:]):
            if derivative(left)*derivative(right) < 0:
                extrema.append(root(derivative, left, right))
        if len(extrema) < 2:
            raise ValueError("no exterior bound radial well")
        top, bottom = extrema[:2]
        # A nearly double root cannot be reliably distinguished from a circular
        # orbit or separatrix at double precision.
        def value_tolerance(u):
            return 16*_EPS*(abs(const) + u*(linear + u*(k + u*(2.0 + q2*u))))

        if radial(top) <= value_tolerance(top):
            raise ValueError("circular or unresolved radial turning points")
        if radial(bottom) >= -value_tolerance(bottom):
            raise ValueError("plunging or separatrix orbit has no bound radial cycle")
        a = root(radial, 0, top)
        b = root(radial, top, bottom)
        # Use the well boundary, rather than a hard test at a and b:
        # a velocity exactly at a radial turn acquires rounding error in E,L.
        if u0 >= bottom:
            raise ValueError("initial position is outside the outer bound radial well")

        # P=(u-a)(b-u) H. Substitute u=a+(b-a) sin^2(chi/2).
        s = a+b
        h_const_minus_one = q2*inv_l2 - 2.0*s + q2*(a*a + a*b + b*b)
        def excess(chi):
            u = a + 0.5*(b-a)*(1.0 - cos(chi))
            hm1 = (q2*u + q2*s - 2.0)*u + h_const_minus_one
            h = 1.0 + hm1
            if h <= 0:
                raise ValueError("unresolved radial separatrix")
            sq = sqrt(h)
            return -hm1/(sq*(1.0 + sq))

        value, error = quad(excess, 0.0, pi, epsabs=2e-14, epsrel=2e-13, limit=160)
        if not isfinite(value) or error > max(3e-13, 3e-12*abs(value)):
            raise ValueError("apsidal integral failed its numerical accuracy check")
        return copysign(1.0, ell)*2.0*value
