"""
Interfaces to various optimizers.
"""

import json
import sys
import warnings
from time import perf_counter
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

from h5py import Group
import numpy as np

# from numpy.typing import NDArray
from scipy.optimize import OptimizeResult

from . import monitor
from . import initpop
from . import lsqerror

from .history import History
from .util import NDArray, format_duration, format_uncertainty, redirect_console

# For typing
from typing import TYPE_CHECKING, List, Tuple, Dict, Any, Optional
from numpy.typing import NDArray

if TYPE_CHECKING:
    from h5py import Group
    from bumps.bayes import BayesDraw
    from bumps.nested_sampling import NestedDraw
    from bumps.dream.state import MCMCDraw


class ConsoleMonitor(monitor.TimedUpdate):
    """
    Display fit progress on the console
    """

    def __init__(self, problem, progress=1, improvement=30):
        monitor.TimedUpdate.__init__(self, progress=progress, improvement=improvement)
        self.problem = problem

    def _print_chisq(self, k, fx, final=False):
        print(f"step {k} cost {self.problem.chisq_str(nllf=fx)}{' [final]' if final else ''}")

    def _print_pars(self, x):
        p = self.problem.getp()
        try:
            self.problem.setp(x)
            print(self.problem.summarize())
        finally:
            self.problem.setp(p)

    def show_progress(self, history):
        self._print_chisq(history.step[0], history.value[0])
        sys.stdout.flush()

    def show_improvement(self, history):
        self._print_pars(history.point[0])
        sys.stdout.flush()

    def final(self, history: History, best: Dict[str, Any]):
        k = history.step[0] if history.step else 0
        self._print_chisq(k, best["value"], final=True)
        self._print_pars(best["point"])
        print(f"time {format_duration(history.time[0])}")
        sys.stdout.flush()

    def info(self, message: str):
        print(message)
        sys.stdout.flush()


class CheckpointMonitor(monitor.TimedUpdate):
    """
    Periodically save fit state so that it can be resumed later.
    """

    #: Function to call at each checkpoint.
    checkpoint = None  # type: Callable[None, None]

    def __init__(self, checkpoint, progress=60 * 30):
        monitor.TimedUpdate.__init__(self, progress=progress, improvement=np.inf)
        self.checkpoint = checkpoint
        self._first = True

    def show_progress(self, history):
        # Skip the first checkpoint since it only contains the
        # start/resume state
        if self._first:
            self._first = False
        else:
            self.checkpoint(history)

    def show_improvement(self, history):
        pass


class StepMonitor(monitor.Monitor):
    """
    Collect information at every step of the fit and save it to a file.

    *fid* is the file to save the information to
    *fields* is the list of "step|time|value|point" fields to save

    The point field should be last in the list.
    """

    FIELDS = ["step", "time", "value", "point"]

    def __init__(self, problem, fid, fields=FIELDS):
        if any(f not in self.FIELDS for f in fields):
            raise ValueError("invalid monitor field")
        self.fid = fid
        self.fields = fields
        self.problem = problem
        self._pattern = "%%(%s)s\n" % (")s %(".join(fields))
        fid.write("# " + " ".join(fields) + "\n")

    def config_history(self, history):
        history.requires(time=1, value=1, point=1, step=1)

    def update(self, history):
        point = " ".join("%.15g" % v for v in history.point[0])
        time = "%g" % history.time[0]
        step = "%d" % history.step[0]
        value = "%.15g" % (self.problem.chisq(nllf=history.value[0]))
        out = self._pattern % dict(point=point, time=time, value=value, step=step)
        self.fid.write(out)

    __call__ = update


class MonitorRunner(object):
    """
    Adaptor which allows solvers to accept progress monitors.

    The stopping() method manages checks for abort and timeout.
    """

    def __init__(self, monitors: List[monitor.Monitor], problem, abort_test=None, max_time=0.0):
        self.monitors = monitors
        self.history = History(time=1, step=1, point=1, value=1, population_points=1, population_values=1)
        # Pre-populate history.time so we can call stopping() before the first update.
        self.history.update(time=0.0)
        for M in self.monitors:
            M.config_history(self.history)
        self._start = perf_counter()
        self.max_time = max_time
        self.abort_test = abort_test if abort_test is not None else lambda: False

    def update(
        self,
        step: int,
        point: NDArray,
        value: float,
        population_points: Optional[NDArray] = None,
        population_values: Optional[NDArray] = None,
    ):
        # Note: DEFit doesn't use MonitorRunner for config/update
        self.history.update(
            time=perf_counter() - self._start,
            step=step,
            point=point,
            value=value,
            population_points=population_points,
            population_values=population_values,
        )
        for M in self.monitors:
            M(self.history)

    __call__ = update

    def stopping(self):
        return self.abort_test() or (self.history.time[0] >= self.max_time > 0)

    def info(self, message: str):
        for M in self.monitors:
            monitor_message = getattr(M, "info", None)
            if monitor_message is not None:
                monitor_message(message)

    def final(self, point: NDArray, value: float):
        best = dict(point=point, value=value)
        for M in self.monitors:
            monitor_final = getattr(M, "final", None)
            if monitor_final is not None:
                monitor_final(self.history, best)


class FitBase(object):
    """
    FitBase defines the interface from bumps models to the various fitting
    engines available within bumps.

    Each engine is defined in its own class with a specific set of attributes
    and methods.

    The *name* attribute is the name of the optimizer.  This is just a simple
    string.

    The *settings* attribute is a list of pairs (name, default), where the
    names are defined as fields in FitOptions.  A best attempt should be
    made to map the fit options for the optimizer to the standard fit options,
    since each of these becomes a new command line option when running
    bumps.  If that is not possible, then a new option should be added
    to FitOptions.  A plugin architecture might be appropriate here, if
    there are reasons why specific problem domains might need custom fitters,
    but this is not yet supported.

    Each engine takes a fit problem in its constructor.

    The :meth:`solve` method runs the fit.  It accepts a
    monitor to track updates, a mapper to distribute work and
    key-value pairs defining the settings.

    There are a number of optional methods for the fitting engines.  Basically,
    all the methods in :class:`FitDriver` first check if they are specialized
    in the fit engine before performing a default action.

    The *load*/*save* methods load and save the fitter state in a given
    directory with a specific base file name.  The fitter can choose a file
    extension to add to the base name.  Some care is needed to be sure that
    the extension doesn't collide with other extensions such as .mon for
    the fit monitor.

    The *plot* method shows any plots to help understand the performance of
    the fitter, such as a convergence plot showing the the range of values
    in the population over time, as well as plots of the parameter uncertainty
    if available.  The plot should work within  is given a figure canvas to work with

    The *stderr*/*cov* methods should provide summary statistics for the
    parameter uncertainties.  Some fitters, such as MCMC, will compute these
    directly from the population.  Others, such as BFGS, will produce an
    estimate of the uncertainty as they go along.  If the fitter does not
    provide these estimates, then they will be computed from numerical
    derivatives at the minimum in the FitDriver method.
    """

    name: str
    """Display name for the fit method"""
    id: str
    """Short name for the fit method, used as --id on the command line."""
    # TODO: Replace list of tuples with an ordered dictionary?
    settings: List[Tuple[str, Any]]
    """Available fitting options and their default values."""
    state: Any = None
    """
    Internal fit state. If the state object has a draw method this should return
    a set of points from the posterior probability distribution for the fit.
    """
    problem: "bumps.fitproblem.FitProblem"
    "The problem that is being fit."

    def __init__(self, problem: "bumps.fitproblem.FitProblem"):
        """Initialize a fit method for a given problem."""
        self.problem = problem

    def solve(self, monitors: MonitorRunner, mapper=None, **options):
        raise NotImplementedError()

    @classmethod
    def max_steps(
        cls,
        problem: Optional["bumps.fitproblem.FitProblem"] = None,
        options: Optional[Dict[str, Any]] = None,
        fit_state: Any = None,
    ) -> int:
        """
        Return the maximum number of steps the fitter will take based on
        the given options, resuming from *fit_state* if it is not None.

        Default implementation just returns the 'steps' option multiplied by 'starts',
        """
        options = _fill_defaults(options, cls.settings)
        starts = max(options.get("starts", 1), 1)
        steps = options.get("steps", 1) * starts
        return steps

    @staticmethod
    def h5dump(group: "Group", state: Any) -> None:
        """
        Store fitter.state into the given HDF5 Group.

        This will be restored by the corresponding h5load, then passed
        to the fitter to resume from its current state. This strategy
        is particularly useful for MCMC analysis where you may need more
        iterations for the chains to reach equilibrium.  It is also the
        basis of checkpoint/restore operations for fitters such as de
        and amoeba which manage a population, though in those cases the
        best point seen so far may be good enough.
        """
        # Default is nothing to save because resume isn't supported for the fitter
        ...

    @staticmethod
    def h5load(group: "Group") -> Any:
        """
        Load internal fit state from the group saved by h5dump. Note that
        this function will be responsible for migrating state from older
        versions to newer versions of the saved representation.
        """
        return None


class MultiStart(FitBase):
    """
    Multi-start monte carlo fitter.

    This fitter wraps a local optimizer, restarting it a number of times
    to give it a chance to find a different local minimum.  If the jump
    radius is non-zero, then restart near the best fit, otherwise restart at
    random.
    """

    name = "Multistart Monte Carlo"
    settings = [("starts", 100), ("jump", 0)]

    def __init__(self, fitter: FitBase):
        FitBase.__init__(self, fitter.problem)
        self.fitter = fitter

    def solve(self, monitors: MonitorRunner, mapper=None, **options):
        starts = max(options.pop("starts", 1), 1)
        jump = options.pop("jump", 0)
        x_best, f_best, chisq_best = None, np.inf, None
        for k in range(starts):
            x, fx = self.fitter.solve(monitors=monitors, mapper=mapper, **options)
            chisq = self.problem.chisq_str(nllf=fx)
            if fx < f_best:
                x_best, f_best, chisq_best = x, fx, chisq
                monitors.info(f"fit {k + 1} of {starts}: {chisq} [new best]")
            else:
                monitors.info(f"fit {k + 1} of {starts}: {chisq} [best={chisq_best}]")
            if k >= starts - 1 or monitors.stopping():
                break
            if jump == 0.0:
                self.problem.randomize()
            else:
                pop = initpop.eps_init(1, x_best, self.problem.bounds(), use_point=False, eps=jump)
                self.problem.setp(pop[0])
            # print(f"jump={jump} moving from {x} to {self.problem.getp()}")
        return x_best, f_best

    @classmethod
    def max_steps(
        cls, problem: Optional["bumps.fitproblem.FitProblem"] = None, options: Optional[Dict[str, Any]] = None
    ) -> int:
        raise ValueError("Cannot call max steps on MultiStart directly; use the wrapped fitter.")


class DEFit(FitBase):
    """
    Classic Storn and Price differential evolution optimizer.
    """

    name = "Differential Evolution"
    id = "de"
    settings = [
        ("steps", 1000),
        ("pop", 10),
        ("CR", 0.9),
        ("F", 2.0),
        ("ftol", 1e-8),
        ("xtol", 1e-6),  # ('stop', ''),
    ]
    state = None

    def solve(self, monitors: MonitorRunner, mapper=None, **options):
        options = _fill_defaults(options, self.settings)
        from .mystic.optimizer import de
        from .mystic.solver import Minimizer
        from .mystic import stop

        if mapper is not None:
            _mapper = lambda p, v: mapper(v)
        else:
            _mapper = lambda p, v: list(map(self.problem.nllf, v))
        resume = self.state is not None
        steps = options["steps"] + (self.state["step"][-1] if resume else 0)
        strategy = de.DifferentialEvolution(
            npop=options["pop"], CR=options["CR"], F=options["F"], crossover=de.c_bin, mutate=de.rand1u
        )
        success = parse_tolerance(options)
        failure = stop.Steps(steps)
        # Step adds to current step number if resume
        minimize = Minimizer(
            strategy=strategy,
            problem=self.problem,
            # TODO: use MonitorRunner update within DE
            history=monitors.history,
            monitors=monitors.monitors,
            success=success,
            failure=failure,
        )
        if self.state is not None:
            monitors.history.restore(self.state)
        x = minimize(mapper=_mapper, abort_test=monitors.stopping, resume=resume)
        self.state = monitors.history.snapshot()
        # print("final de state", self.state)
        # print(minimize.termination_condition())
        # with open("/tmp/evals","a") as fid:
        #   print >>fid,minimize.history.value[0],minimize.history.step[0],\
        #       minimize.history.step[0]*options['pop']*len(self.problem.getp())
        return x, monitors.history.value[0]

    def load(self, input_path):
        self.state = _de_load_history(input_path)

    def save(self, output_path):
        _de_save_history(output_path, self.state)

    @staticmethod
    def h5load(group: "Group") -> Any:
        from .state import read_json

        return read_json(group, "DE_history")

    @staticmethod
    def h5dump(group: "Group", state: Dict[str, Any]):
        from .state import write_json

        write_json(group, "DE_history", state)


def parse_tolerance(options):
    from .mystic import stop

    if options.get("stop", ""):
        return stop.parse_condition(options["stop"])

    xtol, ftol = options["xtol"], options["ftol"]
    if xtol == 0:
        if ftol == 0:
            return None
        if ftol < 0:
            return stop.Rf(-ftol, scaled=True)
        return stop.Rf(ftol, scaled=False)
    else:
        if xtol == 0:
            return None
        if xtol < 0:
            return stop.Rx(-xtol, scaled=True)
        return stop.Rx(xtol, scaled=False)


def _de_history_file(path):
    return path + "-history.json"


def _de_load_history(path):
    """
    Load fitter details from a history file.
    """
    import json

    with open(_de_history_file(path), "r") as fid:
        return json.load(fid)


def _de_save_history(path, state):
    """
    Save fitter details to a history file as JSON.

    The content of the details are fitter specific.
    """
    import json

    with open(_de_history_file(path), "w") as fid:
        json.dump(state, fid)


class BFGSFit(FitBase):
    """
    BFGS quasi-newton optimizer.

    BFGS estimates Hessian and its Cholesky decomposition, but initial
    tests give uncertainties quite different from the directly computed
    Jacobian in Levenburg-Marquardt or the Hessian estimated at the
    minimum by numerical differentiation.

    To use the internal 'H' and 'L' and save some computation time, then
    use::

        C = lsqerror.chol_cov(fit.result['L'])
        stderr = lsqerror.stderr(C)
    """

    name = "Quasi-Newton BFGS"
    id = "newton"
    # TODO: are these defaults a problem when the problem is single precision? See issue #110.
    settings = [("steps", 3000), ("ftol", 1e-6), ("xtol", 1e-12), ("starts", 1), ("jump", 0)]

    def solve(self, monitors: MonitorRunner, mapper=None, **options):
        options = _fill_defaults(options, self.settings)
        from .quasinewton import quasinewton

        def update(step, x, fx):
            monitors(step=step, point=x, value=fx, population_points=[x], population_values=[fx])
            return not monitors.stopping()

        result = quasinewton(
            fn=self.problem.nllf,
            x0=self.problem.getp(),
            monitor=update,
            itnlimit=options["steps"],
            gradtol=options["ftol"],
            steptol=1e-12,
            macheps=1e-8,
            eta=1e-8,
        )
        self.result = result
        # code = result['status']
        # from .quasinewton import STATUS
        # print("%d: %s, x=%s, fx=%s"
        #      % (code, STATUS[code], result['x'], result['fx']))
        return result["x"], result["fx"]


class PSFit(FitBase):
    """
    Particle swarm optimizer.
    """

    name = "Particle Swarm"
    id = "ps"
    settings = [("steps", 3000), ("pop", 1)]

    def solve(self, monitors: MonitorRunner, mapper=None, **options):
        from .random_lines import particle_swarm

        options = _fill_defaults(options, self.settings)
        if mapper is None:
            mapper = lambda x: list(map(self.problem.nllf, x))

        def update(step, x, fx, k):
            monitors(step=step, point=x[:, k], value=fx[k], population_points=x.T, population_values=fx)
            return not monitors.stopping()

        low, high = self.problem.bounds()
        cfo = dict(
            parallel_cost=mapper,
            n=len(low),
            x0=self.problem.getp(),
            x1=low,
            x2=high,
            f_opt=0,
            monitor=update,
        )
        npop = int(cfo["n"] * options["pop"])

        result = particle_swarm(cfo, npop, maxiter=options["steps"])
        satisfied_sc, n_feval, f_best, x_best = result

        return x_best, f_best


class RLFit(FitBase):
    """
    Random lines optimizer.
    """

    name = "Random Lines"
    id = "rl"
    settings = [("steps", 3000), ("pop", 0.5), ("CR", 0.9), ("starts", 20), ("jump", 0)]

    def solve(self, monitors: MonitorRunner, mapper=None, **options):
        from .random_lines import random_lines

        options = _fill_defaults(options, self.settings)
        if mapper is None:
            mapper = lambda x: list(map(self.problem.nllf, x))

        def update(step, x, fx, k):
            monitors(step=step, point=x[:, k], value=fx[k], population_points=x.T, population_values=fx)
            return not monitors.stopping()

        low, high = self.problem.bounds()
        cfo = dict(
            parallel_cost=mapper,
            n=len(low),
            x0=self.problem.getp(),
            x1=low,
            x2=high,
            f_opt=0,
            monitor=update,
        )
        npop = max(int(cfo["n"] * options["pop"]), 3)

        result = random_lines(cfo, npop, maxiter=options["steps"], CR=options["CR"])
        satisfied_sc, n_feval, f_best, x_best = result

        return x_best, f_best


class PTFit(FitBase):
    """
    Parallel tempering optimizer.
    """

    name = "Parallel Tempering"
    id = "pt"
    settings = [("steps", 400), ("nT", 24), ("CR", 0.9), ("burn", 100), ("Tmin", 0.1), ("Tmax", 10.0)]

    def solve(self, monitors: MonitorRunner, mapper=None, **options):
        options = _fill_defaults(options, self.settings)
        # TODO: no mapper??
        from .partemp import parallel_tempering

        def update(step, x, fx, P, E):
            monitors(step=step, point=x, value=fx, population_points=P, population_values=E)
            return not monitors.stopping()

        t = np.logspace(np.log10(options["Tmin"]), np.log10(options["Tmax"]), options["nT"])
        history = parallel_tempering(
            nllf=self.problem.nllf,
            p=self.problem.getp(),
            bounds=self.problem.bounds(),
            # logfile="partemp.dat",
            T=t,
            CR=options["CR"],
            steps=options["steps"],
            burn=options["burn"],
            monitor=update,
        )
        return history.best_point, history.best


class SimplexFit(FitBase):
    """
    Nelder-Mead simplex optimizer.
    """

    name = "Nelder-Mead Simplex"
    id = "amoeba"
    settings = [("steps", 1000), ("radius", 0.15), ("xtol", 1e-6), ("ftol", 1e-8), ("starts", 1), ("jump", 0.01)]

    def solve(self, monitors: MonitorRunner, mapper=None, **options):
        from .simplex import simplex

        options = _fill_defaults(options, self.settings)

        # TODO: no mapper??
        # print("bounds", self.problem.bounds())
        def update(k, n, x, fx):
            monitors(step=k, point=x[0], value=fx[0], population_points=x, population_values=fx)

        result = simplex(
            f=self.problem.nllf,
            x0=self.problem.getp(),
            bounds=self.problem.bounds(),
            abort_test=monitors.stopping,
            update_handler=update,
            maxiter=options["steps"],
            radius=options["radius"],
            xtol=options["xtol"],
            ftol=options["ftol"],
        )
        # Let simplex propose the starting point for the next amoeba
        # fit in a multistart amoeba context.  If the best is always
        # used, the fit can get stuck in a local minimum.
        self.problem.setp(result.next_start)
        # print("amoeba %s %s"%(result.x,result.fx))
        return result.x, result.fx


class MPFit(FitBase):
    """
    MPFit optimizer.
    """

    name = "Levenberg-Marquardt"
    id = "lm"
    settings = [("steps", 200), ("ftol", 1e-10), ("xtol", 1e-10), ("starts", 1), ("jump", 0)]

    def solve(self, monitors=None, mapper=None, **options):
        from .mpfit import mpfit

        options = _fill_defaults(options, self.settings)
        self._low, self._high = self.problem.bounds()
        self._stopping = monitors.stopping
        x0 = self.problem.getp()
        parinfo = []
        for low, high in zip(*self.problem.bounds()):
            parinfo.append(
                {
                    #'value': None,  # passed in by xall instead
                    #'fixed': False,  # everything is varying
                    "limited": (np.isfinite(low), np.isfinite(high)),
                    "limits": (low, high),
                    #'parname': '',  # could probably ask problem for this...
                    # From the code, default step size is sqrt(eps)*abs(value)
                    # or eps if value is 0.  This seems okay.  The other
                    # other alternative is to limit it by bounds.
                    #'step': 0,  # compute step automatically
                    #'mpside': 0,  # 1, -1 or 2 for right-, left- or 2-sided deriv
                    #'mpmaxstep': 0.,  # max step for this parameter
                    #'tied': '',  # parameter expressions tying fit parameters
                    #'mpprint': 1,  # print the parameter value when iterating
                }
            )

        def update(fcn, p, k, fnorm, functkw=None, parinfo=None, quiet=0, dof=None, **extra):
            # The mpfit residuals are set up so that fnorm = sumsq residuals = 2*nllf.
            monitors(step=k, point=p, value=fnorm / 2)
            if monitors.stopping():
                return -1

        result = mpfit(
            fcn=self._residuals,
            xall=x0,
            parinfo=parinfo,
            autoderivative=True,
            fastnorm=True,
            double=0,  # use single precision machine epsilon for derivative step
            # damp=0,  # no damping when damp=0
            # Stopping conditions
            ftol=options["ftol"],
            xtol=options["xtol"],
            # gtol=1e-100, # exclude gtol test
            maxiter=options["steps"],
            # Progress monitor
            iterfunct=update,
            nprint=1,  # call monitor each iteration
            quiet=True,  # leave it to monitor to print any info
            # Returns values
            nocovar=True,  # use our own covar calculation for consistency
        )
        # Note that result.perror contains dx and result.covar contains cov.
        # See mpfit.py:781 for status codes. We are returning -1 for user abort.
        if result.status > 0 or result.status == -1:
            x = result.params
            # TODO: mpfit sometimes returns root chisq and sometimes chisq
            # Use nllf() as the resulting cost function for consistency with other fitters.
            # Should be able to use fnorm/2 but it is broken in mpfit.
            if not (self.problem.getp() == x).all():
                self.problem.setp(x)
            fx = self.problem.nllf()
        else:
            x, fx = None, None

        return x, fx

    def _residuals(self, p, fjac=None):
        # # Returning -1 here stops immediately rather than completing the step. This is
        # # different from the other fitters, which wait for the step to complete.
        # if self._stopping():
        #     return -1, None

        # Evaluating with new data point so update
        self.problem.setp(p)

        # Tally costs for residuals and broken constraints. Treat prior probabilities on
        # the parameters and broken constraints as additional measurements. The result
        # should be that fnorm = sumsq residuals = 2 * nllf
        extra_cost, failing_constraints = self.problem.constraints_nllf()
        residuals = np.hstack((self.problem.residuals().flat, self.problem.parameter_residuals(), np.sqrt(extra_cost)))
        # print("sumsq resid", np.sum(residuals**2), "nllf", self.problem.nllf()*2)

        # # Spread the cost over the residuals.  Since we are smoothly increasing
        # # residuals as we leave the boundary, this should push us back into the
        # # boundary (within tolerance) during the lm fit.
        # residuals += np.sign(residuals) * (extra_cost / len(residuals))
        return 0, residuals


class LevenbergMarquardtFit(FitBase):
    """
    Levenberg-Marquardt optimizer.
    """

    name = "Levenberg-Marquardt (scipy.leastsq)"
    id = "scipy.leastsq"
    settings = [("steps", 200), ("ftol", 1.5e-8), ("xtol", 1.5e-8)]
    # LM also has
    #    gtol: orthoganality between jacobian columns
    #    epsfcn: numerical derivative step size
    #    factor: initial radius
    #    diag: variable scale factors to bring them near 1

    def solve(self, monitors: MonitorRunner, mapper=None, **options):
        from scipy import optimize

        options = _fill_defaults(options, self.settings)
        self._low, self._high = self.problem.bounds()
        x0 = self.problem.getp()
        maxfev = options["steps"] * (len(x0) + 1)
        monitors(step=0, point=x0, value=self.problem.nllf())
        result = optimize.leastsq(
            self._bounded_residuals,
            x0,
            ftol=options["ftol"],
            xtol=options["xtol"],
            maxfev=maxfev,
            epsfcn=1e-8,
            full_output=True,
        )
        x, cov_x, info, mesg, success = result
        if not 1 <= success <= 4:
            # don't treat "reached maxfev" as a true failure
            if "reached maxfev" in mesg:
                # unless the x values are bad
                if not np.all(np.isfinite(x)):
                    x = None
                    mesg = "Levenberg-Marquardt fit failed with bad values"
            else:
                x = None
        self._cov = cov_x if x is not None else None
        # compute one last time with x forced inside the boundary, and using
        # problem.nllf as returned by other optimizers.  We will ignore the
        # covariance output and calculate it again ourselves.  Not ideal if
        # f is expensive, but it will be consistent with other optimizers.
        if x is not None:
            x += self._stray_delta(x)
            self.problem.setp(x)
            fx = self.problem.nllf()
        else:
            fx = None
        monitors(step=1, point=x, value=self.problem.nllf())
        return x, fx

    def _bounded_residuals(self, p):
        # Force the fit point into the valid region
        stray = self._stray_delta(p)
        stray_cost = np.sum(stray**2)
        if stray_cost > 0:
            stray_cost += 1e6
        self.problem.setp(p + stray)
        # treat prior probabilities on the parameters as additional
        # measurements
        residuals = np.hstack((self.problem.residuals().flat, self.problem.parameter_residuals()))
        # Tally costs for straying outside the boundaries plus other costs
        constraints_cost, failing_constraints = self.problem.constraints_nllf()
        extra_cost = stray_cost + constraints_cost
        # Spread the cost over the residuals.  Since we are smoothly increasing
        # residuals as we leave the boundary, this should push us back into the
        # boundary (within tolerance) during the lm fit.
        residuals += np.sign(residuals) * (extra_cost / len(residuals))
        return residuals

    def _stray_delta(self, p):
        """calculate how far point is outside the boundary"""
        return np.where(p < self._low, self._low - p, 0) + np.where(p > self._high, self._high - p, 0)

    def cov(self):
        return self._cov


class SnobFit(FitBase):
    name = "SNOBFIT"
    id = "snobfit"
    settings = [("steps", 200)]

    def solve(self, monitors: MonitorRunner, mapper=None, **options):
        options = _fill_defaults(options, self.settings)
        # TODO: no mapper??
        from snobfit.snobfit import snobfit

        def update(k, x, fx, improved):
            # TODO: snobfit does have a population...
            monitors(step=k, point=x, value=fx, population_points=[x], population_values=[fx])

        x, fx, _ = snobfit(self.problem, self.problem.getp(), self.problem.bounds(), fglob=0, callback=update)
        return x, fx


class DreamModel:
    """
    DREAM wrapper for fit problems. Implements dream.core.Model protocol.
    """

    labels: List[str]
    bounds: NDArray

    def __init__(self, problem=None, mapper=None):
        """
        Create a sampling from the multidimensional likelihood function
        represented by the problem set using dream.
        """
        # print "dream"
        self.problem = problem
        self.bounds = self.problem.bounds()
        self.labels = self.problem.labels()

        self.mapper = mapper if mapper else lambda p: list(map(self.nllf, p))

    def map(self, pop):
        # print "calling mapper",self.mapper
        return -np.array(self.mapper(pop))


def map_labels(labels: list, old_labels: list) -> list:
    """Return (new_index, old_index) pairs for every label in *labels* that also
    appears in *old_labels*.

    Duplicates are matched in order: the first occurrence of a value in *labels*
    maps to the first unused occurrence in *old_labels*, the second to the second,
    and so on.

    # TODO: Use map_labels() to simplify fitproblem.load_pars()
    """
    from collections import defaultdict

    # Build a list of old positions for each label (to handle duplicates).
    idx_map: defaultdict = defaultdict(list)
    for j, s in enumerate(old_labels):
        idx_map[s].append(j)

    pairs = []
    for i, s in enumerate(labels):
        if idx_map[s]:
            j = idx_map[s].pop(0)
            pairs.append((i, j))

    return pairs


def _set_problem_vars(state: "BayesDraw", problem):
    """
    Copy the derived, visible and integer variable settings from *problem*.
    """
    # TODO: Serialize derived/visible/integer variable support with fitproblem.
    # TODO: Use parameter expressions for derived vars rather than a function.
    # TODO: Allow fixed parameters as part of the derived variable function.
    derive, labels = getattr(problem, "derive_vars", (None, None))
    if derive is not None:
        state.set_derived_vars(derive, labels=labels)
    if (visible := getattr(problem, "visible_vars", None)) is not None:
        state.set_visible_vars(visible)
    if (integer := getattr(problem, "integer_vars", None)) is not None:
        state.set_integer_vars(integer)


class DreamFit(FitBase):
    name = "DREAM"
    id = "dream"
    settings = [
        ("samples", int(1e4)),
        ("burn", 100),
        ("pop", 10),
        ("init", "eps"),
        ("thin", 1),
        ("alpha", 0.0),
        ("outliers", "iqr"),
        ("trim", True),
        ("steps", 0),  # deprecated: use --samples instead
    ]

    def __init__(self, problem):
        FitBase.__init__(self, problem)
        self.state = None

    def solve(self, monitors: MonitorRunner, mapper=None, **options):
        from .dream.core import Dream

        options = _fill_defaults(options, self.settings)

        def update(state, pop, logp):
            # Get an early copy of the state
            self.state = monitors.history.fit_state = state
            step = state.generation
            x, fx = state.best()
            monitors(step=step, point=x, value=-fx, population_points=pop, population_values=-logp)
            return True

        if self.state is not None:
            # Number of chains can't change on resume, so ignore pop option and
            # use the existing chain count (negative pop = absolute count in generate).
            population = initpop.generate(self.problem, init=options["init"], pop=-self.state.Npop)
            labels, old_labels = self.problem.labels(), self.state.labels
            if labels != old_labels:
                # Parameter space changed (add/remove/reorder).  Seed matched
                # columns from chain heads, then discard the old state so
                # _run_dream starts fresh without an incompatible history buffer.
                pairs = map_labels(labels, old_labels)
                if pairs:
                    new_index, old_index = zip(*pairs)
                    old_population, _ = self.state._last_gen()
                    population[:, list(new_index)] = old_population[:, list(old_index)]
                self.state = None
        else:
            population = initpop.generate(self.problem, **options)

        pop_size = population.shape[0]
        draws, steps = int(options["samples"]), options["steps"]
        if steps == 0:
            steps = (draws + pop_size - 1) // pop_size
        monitors.info(f"# burn: {options['burn']} # steps: {steps}, # draws: {pop_size * steps}")

        population = population[None, :, :]
        # print(f"Running dream with {population.shape=} {pop_size=} {steps=}")
        sampler = Dream(
            model=DreamModel(self.problem, mapper),
            population=population,
            draws=pop_size * steps,
            burn=pop_size * options["burn"],
            thinning=options["thin"],
            monitor=update,
            alpha=options["alpha"],
            outlier_test=options["outliers"],
            DE_noise=1e-6,
        )

        self.state = sampler.sample(state=self.state, abort_test=monitors.stopping)
        # print("<<< Dream is done sampling >>>")

        # If "trim" option is enabled, automatically set the portion, otherwise use
        # the default 100% that was set at the start of sampler.sample.
        if options.get("trim", False):
            self.state.portion = self.state.trim_portion()
        # print("trimming", options['trim'], self._trimmed)
        self.state.mark_outliers()
        # Note that best is now saved within an hdf5 file, so we no longer need
        # to save it into the sample buffer.
        # self.state.keep_best()
        self.state.title = self.problem.name

        _set_problem_vars(self.state, self.problem)

        x, fx = self.state.best()

        # Check that the last point is the best point
        # points, logp = self.state.sample()
        # assert logp[-1] == fx
        # print(points[-1], x)
        # assert all(points[-1, i] == xi for i, xi in enumerate(x))
        return x, -fx

    def entropy(self, **kw):
        return self.state.entropy(**kw)

    def stderr(self):
        return self.state.stderr()

    # def cov(self):
    #    # Covariance estimate from final 1000 points
    #    return np.cov(self.state.draw().points[-1000:])

    def load(self, input_path):
        from .dream.state import load_state, path_contains_saved_state

        if path_contains_saved_state(input_path):
            print("loading saved state from %s (this might take awhile) ..." % (input_path,))
            fn, labels = getattr(self.problem, "derive_vars", (None, []))
            self.state = load_state(input_path, report=100, derived_vars=len(labels))
        else:
            # Warn if mc files are not found on --resume path
            warnings.warn("No mcmc found; ignoring --resume=%r" % input_path)

    def save(self, output_path):
        self.state.save(output_path)

    @staticmethod
    def h5load(group: "Group") -> "MCMCDraw":
        from .dream.state import h5load

        return h5load(group)

    @staticmethod
    def h5dump(group: "Group", state: "MCMCDraw"):
        from .dream.state import h5dump

        h5dump(group, state)

    def plot(self, output_path):
        self.state.show(figfile=output_path)
        self.error_plot(figfile=output_path)

    def show(self):
        pass

    def error_plot(self, figfile):
        # Produce error plot
        import matplotlib.pyplot as plt
        from . import errplot

        # TODO: shouldn't mix calc and display!
        points = errplot.error_points_from_state(self.state)
        res = errplot.calc_errors(self.problem, points)
        if res is not None:
            plt.figure()
            errplot.show_errors(res)
            plt.savefig(figfile + "-errors.png", format="png")

    @classmethod
    def max_steps(
        cls, problem: "bumps.fitproblem.FitProblem", options: Optional[Dict[str, Any]] = None, fit_state: Any = None
    ) -> int:
        from .dream.core import Dream

        options = _fill_defaults(options, cls.settings)
        num_fitparams = len(problem.getp())
        steps = options["steps"]
        if steps == 0:  # Steps not specified; using samples instead
            pop, draws = options["pop"], options["samples"]
            pop_size = _population_size(pop, num_fitparams)
            steps = (draws + pop_size - 1) // pop_size
        steps += options["burn"]  # add burn-in steps
        DE_steps = Dream.DE_steps  # DreamFit does not override DE_steps, uses default
        steps = int(np.ceil((steps - 1) / DE_steps)) * DE_steps + 1  # round up to multiple of DE_steps
        return steps


class NestedSamplerFit(FitBase):
    """
    A nested sampler fitter.

    The *pop* option sets the number of live points. In its relative form it is
    limited below by :attr:`MIN_POP`; a negative *pop* is used as given.
    """

    name = "Nested Sampling"
    id = "ns"
    # lower bound for relative population so we get decent posteriors on small problems
    MIN_POP = 500
    settings = [
        ("steps", 20000),
        ("pop", 100),
        ("dlogz", 0.01),
        ("pfrac", 0.0),
        ("n_effective", 10000),
        ("bound_method", "multi"),
        ("sample_method", "auto"),
    ]

    def __init__(self, problem):
        self.problem = problem
        self.problem.model_reset()

        self.state = None
        self.results = None
        # best (point, cost) seen by the monitors so far
        self._best_point = None
        self._best_value = np.inf

        self.parameters = self.problem.parameters

        self.nested_sampler = None

    def log_likelihood(self, x):
        """
        Calculate the log-likelihood of the model.
        """
        # Note: this is only using nllf from experiment;
        # parameter_nllf is handled implicitly by prior_transform
        # and constraints_nllf is added to the final best value at the end
        self.problem.setp(x)
        return -self.problem.model_nllf()

    def prior_transform(self, u):
        """Transform the parameter space to the unit hypercube."""
        return [parameter.prior.put01(u[i]) for i, parameter in enumerate(self.parameters)]

    def solve(self, monitors: MonitorRunner, mapper=None, **options):
        """
        Fit the problem using nested sampling.

        If there is a state from a previous fit, then continue its run for up to
        *steps* more iterations, keeping its number of live points. Only the
        fitted parameters are checked: the run is invalid if the model or data
        have changed since.
        """
        from dynesty import DynamicNestedSampler
        from dynesty.dynamicsampler import DynamicSamplerStatesEnum, stopping_function, weight_function

        from .nested_sampling import NestedProgress, restore_sampler

        options = _fill_defaults(options, self.settings)
        steps = options["steps"]
        # arguments for stopping criteria
        stop_args = {
            "pfrac": options["pfrac"],
            "evid_thresh": options["dlogz"],
            "target_n_effective": options["n_effective"],
        }

        # the number of live points is only needed by the constructor
        ndim = len(self.parameters)
        nlive = self._nlive(options, ndim)
        self.nested_sampler = DynamicNestedSampler(
            self.log_likelihood,
            self.prior_transform,
            ndim,
            nlive=nlive,
            bound=options["bound_method"],
            sample=options["sample_method"],
        )
        # NestedMonitor reads the progress from the history, as DreamMonitor does the fit state
        progress = monitors.history.nested_progress = NestedProgress(
            self.nested_sampler,
            dlogz_target=options["dlogz"],
            n_effective_target=options["n_effective"],
        )
        if self.state is not None and self.state.labels != self.problem.labels():
            warnings.warn("Can't resume a nested sampling run after the fitted parameters have changed")
        elif self.state is not None:
            restore_sampler(self.nested_sampler, self.state)
        # The state is costly to build, so checkpoints call for it when they need it.
        monitors.history.fit_state = self._snapshot

        # Iterations are numbered from the start of the run, which may be in a previous fit.
        niter = start = self.nested_sampler.it - 1
        stop = start + steps
        aborted = monitors.stopping()

        # baseline initial sampling
        phase = self.nested_sampler.internal_state
        if not aborted and phase in (DynamicSamplerStatesEnum.INIT, DynamicSamplerStatesEnum.INBASE):
            resume = phase == DynamicSamplerStatesEnum.INBASE
            for result in self.nested_sampler.sample_initial(
                dlogz=options["dlogz"], maxiter=steps, save_bounds=False, resume=resume
            ):
                niter += 1
                progress.delta_logz = result.delta_logz
                self.update(monitors, niter)
                if monitors.stopping():
                    aborted = True
                    # Adding the final live points makes no likelihood calls,
                    # so let it complete the initial run.
                    if self.nested_sampler.internal_state == DynamicSamplerStatesEnum.INBASE:
                        break

        if niter == 0:
            # restore starting point as we have no data
            x = self.problem.getp()
            return x, self.problem.nllf(x)

        self.results = self.nested_sampler.results

        # sample in batches until the stopping criterion is reached
        # maxiter is per call, so we need to remove iters as we run
        while not aborted and niter < stop:
            results = self.nested_sampler.results
            done, progress.stop_values = stopping_function(results, args=stop_args, return_vals=True)
            if done:
                if niter == start:
                    monitors.info("# The run already meets the stopping criteria")
                break
            progress.phase, progress.batch, progress.delta_logz = "batch", progress.batch + 1, None
            logl_bounds = weight_function(results)  # derive bounds
            for _ in self.nested_sampler.sample_batch(logl_bounds=logl_bounds, maxiter=stop - niter, save_bounds=False):
                niter += 1
                self.update(monitors, niter)
                # Check for user abort or fit timeout. The partial batch is
                # discarded (it is not combined into the saved run) since its
                # weights are only correct once the batch is complete.
                if monitors.stopping():
                    aborted = True
                    break
            if aborted:
                break
            self.nested_sampler.combine_runs()  # add new samples to previous results
            self.results = self.nested_sampler.results

        # Note: on abort self.results holds the samples from the initial run plus
        # any completed batches, so it is not updated from the sampler here.
        if not aborted:
            self.results = self.nested_sampler.results
        progress.phase = "done"

        monitors.history.fit_state = self._snapshot()
        x, logp = self.state.best()
        return x, -logp

    def _snapshot(self) -> Optional["NestedDraw"]:
        """
        Return the state of the run so far, from which it can be continued.

        While the final live points of the initial run are being added the
        run can't be continued, so the previous state is returned.
        """
        from dynesty.dynamicsampler import DynamicSamplerStatesEnum

        phase = self.nested_sampler.internal_state
        if phase == DynamicSamplerStatesEnum.INBASEADDLIVE:
            return self.state
        if phase == DynamicSamplerStatesEnum.INBASE:
            self.results = self.nested_sampler.results
        x, fx = self._best_sample()
        self.state = self._build_draw(best=(x, -fx))
        return self.state

    def _build_draw(self, best):
        """
        Return the posterior sample as a :class:`~bumps.nested_sampling.NestedDraw`.

        *best* is the best *(point, log likelihood)* of the complete objective,
        which need not be in the sample.
        """
        from dynesty.utils import resample_equal

        from .nested_sampling import NestedDraw, capture_sampler_state

        results = self.results
        # Nested sampling returns unequally weighted points ordered by increasing
        # likelihood. Resample to equal weight to get the unordered posterior
        # sample that the plots and statistics expect, keeping each likelihood
        # with its point.
        index = resample_equal(
            np.arange(len(results.logl)),
            results.importance_weights(),
            rstate=self.nested_sampler.rstate,
        )
        draw = NestedDraw(
            points=results.samples[index],
            logp=results.logl[index],
            labels=self.problem.labels(),
            title=self.problem.name,
            best=best,
            results=results,
            sampler_state=capture_sampler_state(self.nested_sampler),
        )
        _set_problem_vars(draw, self.problem)
        return draw

    def stderr(self):
        return None if self.state is None else self.state.stderr()

    def plot(self, output_path):
        if self.state is not None:
            self.state.show(figfile=output_path)

    def save(self, output_path):
        if self.state is not None:
            self.state.save(output_path)

    @staticmethod
    def h5load(group: "Group") -> "NestedDraw":
        from .nested_sampling import NestedDraw

        return NestedDraw.h5load(group)

    @staticmethod
    def h5dump(group: "Group", state: "NestedDraw"):
        state.h5dump(group)

    def _best_sample(self):
        """
        Return the best sampled point and its cost.
        """
        # because we sample from the prior distribution, we only use the model likelihood
        # in the sampler - so we need to re-add the parameter and constraints prior to
        # get the complete objective function
        samples = self.results.samples
        # the sampling likelihood is -model_nllf. Keep it separate from the
        # prior so that the prior is not counted twice.
        model_nllf = -np.asarray(self.results.logl)

        cost = np.empty(len(samples), "d")
        for k, x in enumerate(samples):
            self.problem.setp(x)
            pparameter, bad_priors = self.problem.parameter_nllf()
            pconstraints, bad_constraints = self.problem.constraints_nllf()
            failing = bad_priors + bad_constraints
            # match FitProblem.nllf: the model cost is replaced by the penalty
            # when the point is infeasible.
            penalty = self.problem.penalty_nllf if failing else model_nllf[k]
            cost[k] = pparameter + pconstraints + penalty
        cost[np.isnan(cost)] = np.inf

        x = samples[np.argmin(cost)]
        # score the chosen point with the complete objective.
        return x, self.problem.nllf(x)

    def update(self, monitors: MonitorRunner, step: int):
        """
        Send one iteration of the sampler to the monitors.

        The reported point is the best point seen so far rather than the
        worst live point that the sampler just discarded.
        """
        population_points, population_values = self._live_points()
        # The live points are all better than the points already removed from
        # the sampler, so the best point of the run is among them. A batch only
        # explores a slice of the likelihood though, so keep the best seen over
        # all the batches rather than just the best of the current live set.
        k = np.argmin(population_values)
        if self._best_point is None or population_values[k] < self._best_value:
            self._best_point = np.array(population_points[k], "d")
            self._best_value = population_values[k]
        monitors.update(
            step=step,
            point=self._best_point,
            value=self._best_value,
            population_points=population_points,
            population_values=population_values,
        )

    def _live_points(self):
        """
        Return (points, cost) for the live points of the sampler.
        """
        sampler = self.nested_sampler.batch_sampler
        if sampler is None:
            sampler = self.nested_sampler.sampler
        return np.asarray(sampler.live_v), -np.asarray(sampler.live_logl)

    @classmethod
    def _nlive(cls, options: Dict[str, Any], num_fitparams: int) -> int:
        """
        Return the number of live points for the given options, which is the
        population size for *pop*, with the relative form limited below by
        :attr:`MIN_POP`.
        """
        nlive = _population_size(options["pop"], num_fitparams)
        # negative pop is used to mean 'absolute pop rather than relative'
        return max(nlive, cls.MIN_POP) if options["pop"] > 0 else nlive

    @classmethod
    def max_steps(
        cls,
        problem: "bumps.fitproblem.FitProblem",
        options: Optional[Dict[str, Any]] = None,
        fit_state: Optional["NestedDraw"] = None,
    ) -> int:
        """
        Return the maximum number of steps the fitter will take based on
        the given options, continuing the run in *fit_state* if it is not None.
        """
        options = _fill_defaults(options, cls.settings)
        nlive = cls._nlive(options, len(problem.getp()))
        start = 0
        if fit_state is not None:
            # steps are numbered from the start of the run, which keeps its live points
            nlive, start = fit_state.nlive, fit_state.results.niter
        # steps only bounds the sampling iterations. Once it is reached the
        # sampler wraps up by yielding the remaining live points one at a
        # time, followed by a final iteration
        return start + options["steps"] + nlive + 1


class Resampler(FitBase):
    # TODO: why isn't cli.resynth using this?

    def __init__(self, fitter):
        self.fitter = fitter
        raise NotImplementedError()

    def solve(self, **options):
        starts = options.pop("starts", 1)
        restart = options.pop("restart", False)
        x, fx = self.fitter.solve(**options)
        points = _resampler(self.fitter, x, samples=starts, restart=restart, **options)
        self.points = points  # save points for later plotting
        return x, fx


def _resampler(fitter, xinit, samples=100, restart=False, **options):
    """
    Refit the result multiple times with resynthesized data, building
    up an array in Result.samples which contains the best fit to the
    resynthesized data.  *samples* is the number of samples to generate.
    *fitter* is the (local) optimizer to use. **kw are the parameters
    for the optimizer.
    """
    x = xinit
    points = []
    try:  # TODO: some solvers already catch KeyboardInterrupt
        for _ in range(samples):
            # print "== resynth %d of %d" % (i, samples)
            fitter.problem.resynth_data()
            if restart:
                fitter.problem.randomize()
            else:
                fitter.problem.setp(x)
            x, fx = fitter.solve(**options)
            points.append(np.hstack((fx, x)))
            # print self.problem.summarize()
            # print "[chisq=%.2f]" % self.problem.chisq(nllf=fx))
    except KeyboardInterrupt:
        # On keyboard interrupt we can declare that we are finished sampling
        # without it being an error condition, so let this exception pass.
        pass
    finally:
        # Restore the state of the problem
        fitter.problem.restore_data()
        fitter.problem.setp(xinit)
    return points


class FitDriver(object):
    def __init__(self, fitclass=None, problem=None, monitors=None, abort_test=None, mapper=None, time=0.0, **options):
        self.fitclass = fitclass
        self.problem = problem
        self.options = options
        self.monitors = [ConsoleMonitor(problem)] if monitors is None else monitors
        self.max_time = time * 3600  # Timeout converted from hours to seconds.
        self.abort_test = abort_test
        self.mapper = mapper if mapper else lambda p: list(map(problem.nllf, p))
        self.fitter = None
        self.result = None
        self._reset_cache()

    def _reset_cache(self):
        """
        Cached values. Deleted by fit() to force recomputation when the new fit is complete.
        """
        self._cov = None
        self._stderr = None
        self._stderr_from_cov = None
        self._chisq = None

    def fit(self, resume=None, fit_state=None):
        """
        Providing *fit_state* allows the fit to resume from a previous state. If None
        then the fit will be started from a clean state.

        The *fitclass* object should provide static methods for *h5dump/h5load* for
        saving and loading the internal state of the fitter to a specific group in an
        hdf5 file. The result of *h5load(group)* can be passed as *fit_state* to resume a
        fit with whatever new options are provided. It is up to the fitter to decide
        how to interpret this. The state can be retrieved from state=driver.fitter.state
        at the end of the fit and saved using *h5dump(group, state)*.

        *resume* (= resume_path / problem.name) is used by the pre-1.0 command line
        interface to provide the base path for the fit state files. For dream this can
        be replaced by the following::

            fn, labels = getattr(problem, "derive_vars", (None, []))
            fit_state = load_state(input_path, report=100, derived_vars=len(labels))
        """
        self._reset_cache()

        # Awkward interface for dump/load state. The structure of the state depends on
        # the fit method, so we need to delegate dump/load to the Fitter class. However,
        # the fitter is not instantiated outside of the fit method, so dump/load must
        # be static methods on fitclass, with load called before the fit and dump after.
        # A further complication is checkpointing, which requires that the state be
        # available and up to date when the checkpoint is requested.
        fitter = self.fitclass(self.problem)
        fitter.state = fit_state
        if resume and hasattr(fitter, "load"):
            fitter.load(resume)
        starts = self.options.get("starts", 1)
        if starts > 1:
            fitter = MultiStart(fitter)
        # TODO: better interface for history management?
        # Keep a handle to the fitter which has state and monitor_runner which has history
        self.fitter = fitter
        self.monitor_runner = MonitorRunner(
            problem=self.problem, monitors=self.monitors, abort_test=self.abort_test, max_time=self.max_time
        )
        x, fx = fitter.solve(
            monitors=self.monitor_runner, abort_test=self.abort_test, mapper=self.mapper, **self.options
        )
        if x is not None:
            self.problem.setp(x)
        self.wall_time = self.monitor_runner.history.time[0]
        self.result = x, fx
        self.monitor_runner.final(point=x, value=fx)
        return x, fx

    def clip(self):
        """
        Force parameters within bounds so constraints are finite.

        The problem is updated with the new parameter values.

        Returns a list of parameter names that were clipped.
        """
        labels = self.problem.labels()
        values = self.problem.getp()
        bounds = self.problem.bounds()
        new_values = np.clip(values, bounds[0], bounds[1])
        clipped = [name for name, old, new in zip(labels, values, new_values) if old != new]
        self.problem.setp(new_values)
        return clipped

    def entropy(self, method=None):
        if hasattr(self.fitter, "entropy"):
            return self.fitter.entropy(method=method)
        else:
            from .dream import entropy

            return entropy.cov_entropy(self.cov()), 0

    def chisq(self):
        if self._chisq is None:
            self._chisq = self.problem.chisq()
        return self._chisq

    def cov(self):
        r"""
        Return an estimate of the covariance of the fit.

        Depending on the fitter and the problem, this may be computed from
        existing evaluations within the fitter, or from numerical
        differentiation around the minimum.

        If the problem uses $\chi^2/2$ as its nllf, then the covariance
        is derived from the Jacobian::

            x = fit.problem.getp()
            J = bumps.lsqerror.jacobian(fit.problem, x)
            cov = bumps.lsqerror.jacobian_cov(J)

        Otherwise, the numerical differentiation will use the Hessian
        estimated from nllf::

            x = fit.problem.getp()
            H = bumps.lsqerror.hessian(fit.problem, x)
            cov = bumps.lsqerror.hessian_cov(H)
        """
        # Note: if fit() has not been run then self.fitter is None and in
        # particular, self.fitter will not have a covariance matrix.  In
        # this case, the code will fall through to computing the covariance
        # matrix directly from the problem.  It will use the initial value
        # stored in the problem parameters because results will also be None.
        if self._cov is None and hasattr(self.fitter, "cov"):
            self._cov = self.fitter.cov()
            # print("fitter cov", self._cov)
        if self._cov is None:
            x = self.problem.getp() if self.result is None else self.result[0]
            self._cov = self.problem.cov(x)
        return self._cov

    def stderr(self):
        """
        Return an estimate of the standard error of the fit.

        Depending on the fitter and the problem, this may be computed from
        existing evaluations within the fitter, or from numerical
        differentiation around the minimum.
        """
        # Note: if fit() has not been run then self.fitter is None and in
        # particular, self.fitter will not have a stderr method defined so
        # it will compute stderr from covariance.
        if self._stderr is None and hasattr(self.fitter, "stderr"):
            self._stderr = self.fitter.stderr()
        if self._stderr is None:
            # If no stderr from the fitter then compute it from the covariance
            self._stderr = self.stderr_from_cov()
        return self._stderr

    def stderr_from_cov(self):
        """
        Return an estimate of standard error of the fit from covariance matrix.

        Unlike stderr, which uses the estimate from the underlying
        fitter (DREAM uses the MCMC sample for this), *stderr_from_cov*
        estimates the error from the diagonal of the covariance matrix.
        Here, the covariance matrix may have been estimated by the fitter
        instead of the Hessian.
        """
        if self._stderr_from_cov is None:
            self._stderr_from_cov = lsqerror.stderr(self.cov())
        return self._stderr_from_cov

    def show(self):
        if hasattr(self.fitter, "show"):
            self.fitter.show()
        if hasattr(self.problem, "show"):
            self.problem.show()

    # TODO: reenable the "implied variance" calculation
    def _unused_show_err(self):
        """
        Display the error approximation from the numerical derivative.

        Warning: cost grows as the cube of the number of parameters.
        """
        # TODO: need cheaper uncertainty estimate
        # Note: error estimated from hessian diagonal is insufficient.
        err = self.stderr_from_cov()
        # TODO: citation needed
        # The "implied variance" column is obtained by scaling the covariance
        # matrix so that chisq = DOF. Any excess chisq implies increased
        # variance in the measurements, so increased variance in the parameters.
        # This is well defined for linear systems with equal but unknown
        # variance in each measurement, and assumed to be approximately true
        # for nonlinear systems, with the unexplained variance distributed
        # proportionately amongst the measurement uncertainties.
        norm = np.sqrt(self.chisq())
        print("=== Uncertainty from curvature:     name value(unc.)     value(unc./chi)) ===")
        for k, v, dv in zip(self.problem.labels(), self.problem.getp(), err):
            print("%40s %-15s %-15s" % (k, format_uncertainty(v, dv), format_uncertainty(v, dv / norm)))
        print("=" * 75)

    def show_err(self):
        # Note: self.cov() is cached, with reset whenever the fit starts
        dx = lsqerror.stderr(self.cov())
        self.problem.show_err(self.problem.getp(), dx)

    def show_cov(self):
        # Note: self.cov() is cached, with reset whenever the fit starts
        self.problem.show_cov(self.problem.getp(), self.cov())

    def show_entropy(self, method=None):
        print("Calculating entropy...")
        S, dS = self.entropy(method=method)
        print("Entropy: %s bits" % format_uncertainty(S, dS))

    def save(self, output_path):
        # print "calling driver save"
        if hasattr(self.fitter, "save"):
            self.fitter.save(output_path)
        if hasattr(self.problem, "save"):
            self.problem.save(output_path)

    def load(self, input_path):
        # print "calling driver save"
        if hasattr(self.fitter, "load"):
            self.fitter.load(input_path)
        if hasattr(self.problem, "load"):
            self.problem.load(input_path)

    def plot(self, output_path, view=None):
        # print "calling fitter.plot"
        # TODO: what if problem has plotly but not plt?
        if hasattr(self.problem, "plot"):
            self.problem.plot(figfile=output_path, view=view)
        if hasattr(self.fitter, "plot"):
            self.fitter.plot(output_path=output_path)

    def _save_fit_cov(self, output_path):
        model = getattr(self.problem, "name", self.problem.__class__.__name__)
        fitter = self.fitclass.id
        cov = self.cov()
        err = self.stderr_from_cov()
        chisq = self.chisq()

        state = {
            "model": model,
            "fitter": fitter,
        }


# CRUFT: replaced by export_fit, but still used by third parties.
def save_best(fitdriver, problem=None, best=None, view=None):
    """
    Save the fit data, including parameter values, uncertainties and plots.

    *fitdriver* is the fitter that was used to drive the fit.

    *problem* is a FitProblem instance.

    *best* is the parameter set to save.
    """
    if problem is None:
        problem = fitdriver.problem
    if best is None:
        best = fitdriver.result[0]
    # Make sure the problem contains the best value
    if (problem.getp() != best).any():
        problem.setp(best)
    # TODO: use fitproblem.dump_pars(problem, path)
    pardata = "".join("%s %.15g\n" % (name, value) for name, value in zip(problem.labels(), problem.getp()))
    open(problem.output_path + ".par", "wt").write(pardata)

    fitdriver.save(problem.output_path)
    with redirect_console(problem.output_path + ".err"):
        fitdriver.show()
        fitdriver.plot(output_path=problem.output_path, view=view)
    # print "plotting"


def _fill_defaults(options: Optional[Dict[str, Any]], settings: List[Tuple[str, Any]]) -> Dict[str, Any]:
    """
    Returns options dict with missing values filled from settings.
    """
    result = dict(settings)  # settings is a list of (key,value) pairs
    if options is not None:
        result.update(options)
    return result


def _population_size(pop: float, num_fitparams: int) -> int:
    """
    Returns the population size for the *pop* option: *pop* times the number of
    fitted parameters, or -*pop* independent of the number of parameters if
    *pop* is negative.
    """
    return int(np.ceil(pop * num_fitparams)) if pop > 0 else int(-pop)


FITTERS: list[FitBase] = []
FIT_AVAILABLE_IDS: list[str] = []
FIT_ACTIVE_IDS: list[str] = []


def register(fitter, active=True):
    """
    Register a new fitter with bumps, if it is not already there.

    *active* is False if you don't want it showing up in the GUI selector.
    """
    # Check if already registered.
    if fitter in FITTERS:
        return

    # Check that there is no other fitter of that name
    if fitter.id in FIT_AVAILABLE_IDS:
        raise ValueError("There is already a fitter registered as %r" % fitter.id)

    # Register the fitter.
    FITTERS.append(fitter)
    FIT_AVAILABLE_IDS.append(fitter.id)

    # Make it "active" by listing it in the help menu.
    if active:
        FIT_ACTIVE_IDS.append(fitter.id)


# Register the fitters
register(SimplexFit)
register(DEFit)
register(DreamFit)
register(BFGSFit)
register(MPFit)
register(PTFit, active=False)
register(NestedSamplerFit)
# register(PSFit, active=False)
# register(RLFit, active=False)
# register(LevenbergMarquardtFit, active=True)
# register(SnobFit, active=False)

FIT_DEFAULT_ID = SimplexFit.id

assert FIT_DEFAULT_ID in FIT_ACTIVE_IDS
assert all(f in FIT_AVAILABLE_IDS for f in FIT_ACTIVE_IDS)

# TODO: move jupyter notebook support functions to bumps/commands.py, along with load_problem().


def help(*shown):
    import sys
    from IPython.display import display, Markdown

    pages = dict(
        fit="""
Bumps functions:
```python
import bumps.names as bp
bp.help("dream")                                     # display dream plot functions
problem = bp.load_problem(path, args=[arg1, ...])    # load model from script (.py) or export (.json)
options = dict(fit="dream", burn=100)                # fit options (see bumps -h for list)
!bumps --help                                        # show available options
fitresult = bp.fit(problem, **options)               # synchronous fit interface
fitresult = bp.fit(problem, resume=fitresult, **options) # resume a fit from fitresult
bp.plot_convergence(fitresult)                       # show convergence plot
bp.show_results(problem, fitresult)                  # summarize fit results including plots
bp.show_table(problem, result)                       # show just χ² and the parameter uncertainty table
problem.plot()                                       # show model plots
fitresult.state.show()                               # show dream plots
bp.save_fit("session.h5", problem, fitresult, label="example fit")  # append to session.h5
bp.export_fit("/tmp/T1", problem, fitresult, basename="test")       # export /tmp/T1/test.par etc.
problem, fitresult = bp.load_fit_from_session(path)  # load bumps MCMC from session file
problem, fitresult = bp.load_fit_from_export(path)   # load bumps MCMC files that were exported
```
""",
        webview="""
Webview functions:
```python
await bp.start_bumps()                               # start the webview server
bp.display_bumps(height=600)                         # diplay webview in jupyter
await bp.set_problem(problem)                        # send problem to webview
await bp.start_fit_thread(options=options)           # start the webview fit thread
problem, fitresult = await bp.get_fit_from_webview(wait=True) # get fit results from webview
await bp.set_problem(problem, fit=fitresult)         # send problem and results to webview
```
""",
        dream="""
MCMC statistics:
```python
import matplotlib.pyplot as plt
from bumps.dream.views import plot_all, plot_corrmatrix
from bumps.dream.varplot import var_plot_size, plot_vars, plot_var
from bumps.dream.stats import var_stats, format_vars

# Select from the distribution
result.state.show_labels()
draw = result.state.draw(
    portion=1,  # portion to keep, from the right; use 1.0 for all
    derived=lambda p: {'name': expression, ...},  # derived parameters
    selection={'name': (low, hi),...},  # ranges on individual parameters, or logp
    vars=['name', 'name', ...],  # variables to use for stats and plots
    exclude=['name', 'name', ...],  # list nuisance variables you don't want plotted
    thin=1,   # to reduce autocorrelation spikes choose a large thinning value
)
plot_all(draw) # standard plots and tables on the selection

# Summary statistics
vstats = var_stats(draw)  # parameter statistics
print(format_vars(vstats))  # formatted parameter table

# Entropy calculation using Gaussian mixture model (requires `pip install scikit-learn`)
from uncertainties import ufloat as U
from bumps.dream.entropy import gmm_entropy
S, Serr = gmm_entropy(draw.points, n_est=10000) # Entropy from draw
print(f"entropy={U(S, Serr):fS} (Gaussian mixture model)")

# Histograms and correlation plots including outliers
plt.figure()
plot_corrmatrix(draw, vstats=vstats, nbins=50, full=True)  # correlation plot with outliers
plt.figure(figsize=var_plot_size(len(vstats)))
plot_vars(draw, vstats, nbins=50, full=True) # parameter histogram with outliers

# Parameter histogram comparison between fits for problem1 and problem2
draw1, draw2 = result1.state.draw(), result2.state.draw()
par, nsigma = 1, 4
bins = np.linspace(result1.x[par] - nsigma*result1.dx[par], result1.x[par] + nsigma*result1.dx[par], 50)
plt.hist(draw1.points[:, par], bins=bins, alpha=0.5, label=f"{problem1.name or 'problem 1'}", density=True)
plt.hist(draw2.points[:, par], bins=bins, alpha=0.5, label=f"{problem2.name or 'problem 2'}", density=True)
plt.ylabel(f"P({draw1.labels[par]})")
plt.xlabel(f"{draw1.labels[par]}")
plt.title("Parameter distribution comparison")
plt.legend()
```
""",
    )

    if not shown:
        shown = ["fit", "webview"]
    if not all(p in pages for p in shown):
        print("available help:", " ".join(sorted(pages.keys())))
    else:
        src = "\n".join(pages[p] for p in shown)
        if "ipykernel" in sys.modules:
            display(Markdown(src))
        else:
            print(src)


def plot_convergence(results, cutoff=0.25, ax=None):
    """
    Create a convergence plot from the simple fitter results.

    Note that this will not work with a webview FitResults object
    returned from a session file. Those will not have dof defined,
    and use fit_state instead of state.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from .plotutil import coordinated_colors

    convergence, state = results.convergence, getattr(results, "state")
    dof = getattr(results, "dof", 2)

    # Convert quantiles from nllf to nominal chisq
    convergence = np.asarray(convergence) * (2 / dof)
    best, quantiles = convergence[:, 0], convergence[:, 1:]
    nsteps, nquantiles = quantiles.shape
    step = np.arange(1, nsteps + 1)
    if state is not None:
        _, chains, logp = state.chains()
        trim_portion = getattr(state, "portion", 1.0)
        tail = burn_index = len(best) - len(chains)
        trim_index = len(best) - int(len(chains) * trim_portion)
    else:
        burn_index = trim_index = None
        tail = int(cutoff * nsteps)
    c = coordinated_colors(base=(0.4, 0.8, 0.2))

    if ax is None:
        ax = plt.gca()
    if nquantiles == 5:
        ax.fill_between(step[tail:], quantiles[tail:, 1], quantiles[tail:, 3], color=c["light"], label="_nolegend_")
        ax.plot(step[tail:], quantiles[tail:, 2], "-", label="median", color=c["base"])
        ax.plot(step[tail:], quantiles[tail:, 0], ":", label="_nolegend_", color=c["base"])
        # Suppress "worst of population" line
        # ax.plot(step[tail:], quantiles[tail:, 4], ':', label="_nolegend_", color=c["base"])
    ax.plot(step[tail:], best[tail:], "-", label="best", color=c["dark"])
    if trim_index is not None:
        ax.axvline(x=trim_index, color="k", linestyle="--", label="_nolegend_", alpha=0.8)
        ax.axvline(x=burn_index, color="k", linestyle="--", label="_nolegend_", alpha=0.8)

        # Get current axes limits
        y_min, y_max = ax.get_ylim()

        # Calculate annotation positions
        font_height = (y_max - y_min) / 40  # font height approximation
        burn_y = y_max - 2 * font_height
        trim_y = burn_y - (2 * font_height)

        # Add vertical lines with annotations
        ax.text(trim_index + 1, trim_y, "trim", rotation=0, ha="left")
        ax.text(burn_index + 1, burn_y, "burn", rotation=0, ha="left")

    ax.set_xlabel("iteration number")
    ax.set_ylabel("chisq")
    ax.legend()
    # ax.xscale('log')
    # ax.yscale('log')


def load_session(filename):
    """Reload a session file from a saved hdf"""
    from .state import State

    session = State()
    session.read_session_file(filename)

    return session


def load_fit_from_session(filename: Path | str):
    """
    Reload the results from a bumps session file.

    *filename* is a path to an HDF5 file.

    Returns (*problem*, *results*) where *problem* contains
    the model executable and *results* is a scipy
    OptimizationResults object. We add *state* if available
    and *convergence* to the results, similar to simple fit.

    Use *load_session(filename)* directly if you want more control.
    """
    session = load_session(filename)
    problem = session.problem.fitProblem
    fit = session.fitting
    fit_state = getattr(fit, "state", None)
    if fit_state:
        fit_state.mark_outliers()
        fit_state.portion = fit_state.trim_portion()
    results = _build_fit_result(problem, fit)

    return problem, results


def load_fit_from_export(
    path: Path | str,
    modelfile: Path | str | None = None,
    args: list[str] | None = None,
):
    """
    Reload a bumps export directory.

    *path* is the path to the directory, or to a <model>.par file within that
    directory. Use the <model>.par file if you have multiple models exported to
    the same path.

    If *modelfile* is provided then use it, otherwise use <model>.py in the
    current directory. That means you can change to the directory containing
    your model then run bumps with --reload-export=path without having to list
    <model>.py on the command line. This is handy if you have several variations
    saved to different filenames stored along with your data.

    sys.argv is set to *args* before loading the model.
    """
    from bumps.cli import reload_export

    problem, fit = reload_export(path, modelfile=modelfile, args=args)
    results = _build_fit_result(problem, fit)

    return problem, results


def show_results(problem, results: OptimizeResult):
    # print(session.fitting)
    print(f"Fit results for {problem.name or 'problem'}: χ² = {problem.chisq_str()}")
    print(problem.summarize())
    print()
    plot_convergence(results)
    problem.plot(fignum=2)
    if results.state:
        results.state.show()
    else:
        problem.show_err(results.x, results.dx)


def show_table(problem, results):
    print(f"Fit results for {problem.name or 'problem'}: χ² = {problem.chisq_str()}")
    if hasattr(results.state, "draw"):
        from bumps.dream.stats import var_stats, format_vars

        draw = results.state.draw()
        vstats = var_stats(draw)
        print(format_vars(vstats))
    else:
        problem.show_err(results.x, results.dx)


# Note: get fit is currently computing the covariance matrix each time the fit result is
# retrieved. This will go away if it is saved along with the webview fit results.
async def get_fit_from_webview(wait: bool = False):
    """
    Retrieve the current problem and fit result from webview.

    If *wait* then wait for any running fit to complete before fetching.

    Returns the problem and an OptimizerResult similar to the simple fit() result
    """
    from .api import state, wait_for_fit_complete

    # TODO: Any risk of another action happening between fit complete and fetch result?
    if wait:
        await wait_for_fit_complete()
    problem, fit = state.problem.fitProblem, state.fitting
    results = _build_fit_result(problem, fit)
    return problem, results


# TODO: FitResult should include, x, dx, fx, cov, dof, etc.
# TODO: FitResult.fit_state, but OptimizerResult.state
# webview_fit: .state.FitResult
def _build_fit_result(problem, webview_fit):
    x = problem.getp()
    cov = problem.cov(x)
    dx = lsqerror.stderr(cov)
    fx = problem.nllf()
    dof = problem.dof
    # Don't know how many steps in current fit or total after resume, except
    # if the information happens to be stored in state
    fit_state = webview_fit.fit_state
    steps = getattr(fit_state, "total_generations", 0)
    results = OptimizeResult(
        x=x,
        fun=fx,
        # TODO: need better success/status/message handling
        success=True,
        status=0,
        message="successful termination",
        nit=steps,  # number of iterations
        # nfev=0, # number of function evaluations
        # njev, nhev # jacobian and hessian evaluations
        # maxcv=0, # max constraint violation
        # Non-standard results. Note convergence is in nominal chisq
        dx=dx,
        dof=dof,
        labels=problem.labels(),
        numpoints=problem.model_points(),
        chisq=problem.chisq(nllf=fx),
        # webview FitResults
        state=fit_state,
        convergence=webview_fit.convergence,
        method=webview_fit.method,
        options=webview_fit.options,
    )
    # Set nfev from the fitter state for fitters whose state counts the
    # function evaluations. Left unset otherwise, following scipy.
    if (nfev := getattr(fit_state, "nfev", None)) is not None:
        results.nfev = nfev
    return results


# OptimizeResult entries excluded from the exported fit results. The fitter
# state is not JSON serializable and the convergence history belongs with the
# plottable outputs rather than the fit summary; both are available in the
# session file.
_FIT_RESULT_EXCLUDE_FIELDS = ("state", "convergence")


def fit_result_summary(results: OptimizeResult) -> dict:
    """
    Return a JSON-serializable summary of the fit *results*.

    The summary contains every entry from *results* except the fitter state
    and the convergence history. This includes the scipy-convention entries
    (x, dx, fun, success, status, message, nit, ...) plus *labels* (the
    fitted parameter labels, matching the order of x and dx), *numpoints*
    (number of data points) and *chisq* (normalized chi-squared at the best
    point, at full precision). For a model with gaussian independent
    uncertainties the raw sum of squares is chisq*dof.
    """
    return {key: value for key, value in results.items() if key not in _FIT_RESULT_EXCLUDE_FIELDS}


def save_fit_result(problem, fit, filename):
    """
    Save the :func:`fit_result_summary` of *fit* to *filename* as JSON,
    conventionally *<model>-fit.json* in the export directory.

    *fit* may be an :class:`OptimizeResult` or a webview ``FitResult``; the
    latter is converted to an :class:`OptimizeResult` for the summary.
    """
    from .dream.stats import numpy_json

    results = fit if isinstance(fit, OptimizeResult) else _build_fit_result(problem, fit)
    with open(filename, "w") as fid:
        json.dump(fit_result_summary(results), fid, default=numpy_json, sort_keys=True, indent=2)


def test_fit_result_summary():
    class _Problem:
        dof = 8.0

        def getp(self):
            return np.array([1.0, 2.0])

        def cov(self, x):
            return np.diag([0.01, 0.04])

        def nllf(self):
            return 20.0

        def labels(self):
            return ["P1", "P2"]

        def chisq(self, nllf=None):
            return 2 * (self.nllf() if nllf is None else nllf) / self.dof

        def model_points(self):
            return 10

    class _WebviewFit:
        fit_state = None
        convergence = np.zeros((5, 6))
        method = "dream"
        options = {"samples": 100}

    results = _build_fit_result(_Problem(), _WebviewFit())
    assert results["labels"] == ["P1", "P2"]
    assert results["chisq"] == 5.0  # 2*20/8, full precision
    assert results["numpoints"] == 10
    assert results["dof"] == 8.0
    assert results["method"] == "dream"

    summary = fit_result_summary(results)
    # everything except the fitter state and convergence history is exported
    assert "state" not in summary
    assert "convergence" not in summary
    assert set(summary.keys()) == set(results.keys()) - set(_FIT_RESULT_EXCLUDE_FIELDS)
    # the whole summary must survive a json round trip
    from .dream.stats import numpy_json

    data = json.loads(json.dumps(summary, default=numpy_json))
    assert data["x"] == [1.0, 2.0]
    assert data["dx"] == [0.1, 0.2]
    assert data["chisq"] == 5.0


# TODO: Move simplified fit interface to its own file.
# Note: fitproblem is "higher level" so I don't want to import it into fitters.
def fit(
    problem,  # bumps.fitproblem.FitProblem
    method: str = FIT_DEFAULT_ID,
    session: Path | str | None = None,
    resume: OptimizeResult | None = None,
    export: Path | str | None = None,
    name: str | None = None,
    verbose: bool = False,
    parallel: int = 1,
    **options,
) -> OptimizeResult:
    """
    Simplified fit interface.

    Given a fit problem, the name of a fitter and the fitter options, it will
    run the fit and return the best value and standard error of the parameters.

    The keyword argments mostly follow the argument names used in the bumps
    command line interface. Try use *method=method* rather than *fit=method*)

    Returns a scipy *OptimizeResult* object containing *x* and *dx*, plus
    *labels* (the fitted parameter labels, matching the order of x and dx),
    *numpoints* (number of data points) and *chisq* (normalized chi-squared
    at the best point, at full precision). Some
    fitters also include a *result.state* object. For dream this can be used as
    *bumps.dream.views.plot_all(result.state)* to generate the uncertainty
    plots. Use *plot_convergence(result)* to show how the fit progressed.
    *result.convergence* is a vector of current value for each step, or an array
    with best and population quantiles, [best, 0%, 20%, 50%, 80%, 100%].

    Note: All fits report *result.success=True* even if they did not converge.
    Similarly *result.status=0* and *result.message="successful termination"*.

    If *session=path/file.h5* is provided, append the fit to the session
    history, or create a new session if the file doesn't exist.

    If *resume=result* is provided, then attempt to resume the fit from the
    previous result.

    If *export=path* is provided, generate the standard plots and export files
    to the specified directory.

    You can set *name=basename* as the base file name for all files stored in
    the export directory, or use
    *name=problem.name* as the default.

    If *verbose* is true, then the console monitor will be enabled, showing
    progress through the fit and showing the parameter standard error at the end
    of the fit, otherwise it is completely silent.

    If *parallel=n* is provided, then run on *n* separate cpus. By default
    *parallel=1* to run on a single cpu. For slow functions set *parallel=0* to
    run on all cpus. You want to run on a single cpu if your function is already
    parallel (for example using multiprocessing or using gpu code), or if your
    function is so fast that the overhead of transfering data is higher than
    cost of *n* function calls.
    """
    from pathlib import Path
    from scipy.optimize import OptimizeResult
    from .mapper import MPMapper, SerialMapper
    from .fit_thread import ConvergenceMonitor
    from .state import now_string

    # Aliases for backwards compatibility (session=store) and cli compatibility (method=fit)
    # Options parser stores --fit=fitter in fit_options["fit"] rather than fit_options["method"]
    method = options.pop("fit", method)
    session = options.pop("store", session)

    checkpoint_interval = options.pop("checkpoint", None)
    if checkpoint_interval is not None:
        warnings.warn("Checkpointing is not yet implemented in the simple fit interface")
        # if session is None:
        #     warnings.warn("Cannot save checkpoints when no session file is given.")

    # verbose = True
    if method not in FIT_AVAILABLE_IDS:
        raise ValueError("unknown fit method %r not one of %s" % (method, ", ".join(sorted(FIT_ACTIVE_IDS))))
    for fitclass in FITTERS:
        if fitclass.id == method:
            break

    Mapper = MPMapper if parallel != 1 else SerialMapper
    mapper = Mapper.start_mapper(problem, [], cpus=parallel)
    convergence = ConvergenceMonitor(problem)
    monitors = [convergence]

    if verbose:
        monitors.append(ConsoleMonitor(problem))
    driver = FitDriver(fitclass=fitclass, problem=problem, monitors=monitors, mapper=mapper, **options)
    driver.clip()  # make sure fit starts within domain
    # x0 = problem.getp()
    if resume is not None:
        problem.setp(resume.x)

    x, fx = driver.fit(fit_state=None if resume is None else resume.state)

    # TODO: merge OptimizeResult with server FitResult
    # TODO: have driver.fit return FitResult
    dx = driver.stderr()
    dof = problem.dof
    fit_state = driver.fitter.state
    steps = driver.monitor_runner.history.step[0]
    convergence = np.array(convergence.quantiles)
    # Note: OptimizeResult is a dict with dot accessor and a pretty printer.
    # Keys are by convention:
    #   success: bool, status: int, message: str
    #   (x, fun, jac, hess, hess_inv): array
    #   (nit, nfev, njev, nhev): int
    #   maxcv: float # max constraint violation
    result = OptimizeResult(
        x=x,
        fun=fx,
        # TODO: need better success/status/message handling
        success=True,
        status=0,
        message="successful termination",
        nit=steps,  # number of iterations
        # nfev=0, # number of function evaluations
        # njev, nhev # jacobian and hessian evaluations
        # maxcv=0, # max constraint violation
        # Non-standard results. Note convergence is in nominal chisq
        dx=dx,
        dof=dof,
        labels=problem.labels(),
        numpoints=problem.model_points(),
        chisq=problem.chisq(nllf=fx),
        timestamp=now_string(),
        # webview FitResults
        state=fit_state,
        convergence=convergence,
        method=method,
        options=options,
    )
    # Set nfev from the fitter state for fitters whose state counts the
    # function evaluations. Left unset otherwise, following scipy.
    if (nfev := getattr(fit_state, "nfev", None)) is not None:
        result.nfev = nfev

    problem.setp(x)
    if verbose:
        show_table(problem, result)

    if session is not None or export is not None:
        from .serialize import serialize

        try:
            serialize(problem)
            serializer = "dataclass"
        except Exception as exc:
            # import traceback; traceback.print_exc()
            serializer = "cloudpickle"
            if verbose:
                print(f"Problem stored using {serializer}. It may not load in newer python versions.")
                print(f"error: {exc}")
    else:
        serializer = None

    # TODO: can we put this in a function in state.py?
    if session is not None:
        save_fit(path=session, problem=problem, fit=result)

    if export is not None:
        from .api import export_fit

        export_fit(export, problem, result, basename=name)

    return result


# TODO: use time stamp from the end of the fit rather than now in the history file
def save_fit(
    path: Path | str,
    problem,
    fit: OptimizeResult,
    label: str | None = None,
):
    """
    Write a fit to a session file.
    """
    from .state import State, FitResult, ProblemState

    # TODO: strip non-options such as mapper from fit options
    path = Path(path)
    state = State()
    if path.exists():
        state.read_session_file(path)
    state.problem = ProblemState(fitProblem=problem, serializer="dataclass")
    state.fitting = FitResult(
        method=fit.method,
        options=fit.options,
        convergence=fit.convergence,
        fit_state=fit.state,
    )
    # TODO: move the label gnerator into a function so it is the same for simple fit as for webview
    if label is None:
        label = "Fit complete: {result.method}"
    item_name = state.save_to_history(label=label, keep=True)
    state.shared.active_history = item_name
    state.write_session_file(path)


def test_fitters(subtests):
    """
    Run the fit tests to make sure they work.
    """
    from .curve import Curve
    from .fitproblem import FitProblem
    from numpy.testing import assert_allclose

    x = [1, 2, 3, 4, 5, 6]
    y = [2.1, 4.0, 6.3, 8.03, 9.6, 11.9]
    dy = [0.05, 0.05, 0.2, 0.05, 0.2, 0.2]

    def line(x, m, b=0):
        return m * x + b

    M = Curve(line, x, y, dy, m=2, b=2)
    M.m.range(0, 4)
    M.b.range(-5, 5)

    problem = FitProblem(M)

    # Set the tolerance for the tests (relative)
    fit_value_tol = 1e-3
    fit_error_tol = 1e-3
    expected_value = [1.106e-1, 1.970]
    expected_error = [5.799e-2, 2.055e-2]
    # Nested sampling returns the best *sampled* point rather than an optimum
    # so it is a little away from the true minimum;
    # Relative to the intercept (0.11 +/- 0.06) that is a few parts in 1000,
    # so it needs a looser tolerance on the values than the optimizers do.
    fitter_tols = {"ns": 1e-2}

    store = None
    export = None
    verbose = False
    parallel = 1  # Serial fit
    # TODO: test store and export as normal tests rather than one-off tests
    # store = "/tmp/teststore.h5"
    # export = "/tmp/testexport"
    # verbose = True
    # parallel = 0 # Parallel fit
    for i, fitter_name in enumerate(FIT_ACTIVE_IDS):
        with subtests.test(msg=fitter_name, i=i):
            result = fit(
                problem,
                method=fitter_name,
                verbose=verbose,
                store=store,
                export=export,
                parallel=parallel,
                name=fitter_name,
            )
            # get tolerance for fitters with exceptions
            value_tol = fitter_tols.get(fitter_name, fit_value_tol)
            assert_allclose(result.x, expected_value, rtol=value_tol)
            if fitter_name not in ("dream", "ns"):
                # The samplers take their error bars from the posterior sample
                # rather than from the curvature at the optimum, so they vary
                # too much to test.
                assert_allclose(result.dx, expected_error, rtol=fit_error_tol)


def test_nested_resume():
    """
    Continue a nested sampling run from each point it can stop at.
    """
    import pytest
    from dynesty.dynamicsampler import DynamicSamplerStatesEnum as Phase

    from .curve import Curve
    from .fit_thread import EVT_FIT_PROGRESS, DreamMonitor
    from .fitproblem import FitProblem

    x = np.array([1, 2, 3, 4, 5, 6.0])
    y = np.array([2.1, 4.0, 6.3, 8.03, 9.6, 11.9])
    dy = np.array([0.05, 0.05, 0.2, 0.05, 0.2, 0.2])
    M = Curve(lambda x, m, b: m * x + b, x, y, dy, m=2, b=2)
    M.m.range(0, 4)
    M.b.range(-5, 5)
    problem = FitProblem(M)

    # The model is linear so the posterior is gaussian, giving the evidence
    # over the uniform prior on the 4 x 10 box.
    A = np.column_stack([x, np.ones_like(x)]) / dy[:, None]
    chisq = np.linalg.lstsq(A, y / dy, rcond=None)[1]
    logz = -chisq[0] / 2 + np.log(2 * np.pi) - np.linalg.slogdet(A.T @ A)[1] / 2 - np.log(40)

    def run(state=None, phase=None, monitors=(), **options):
        """Fit from *state*, aborting partway through *phase* if given."""

        def abort():
            sampler = driver.fitter.nested_sampler
            return sampler.internal_state == phase and sampler.it > 300

        options = {"pop": -100, "dlogz": 0.5, "n_effective": 500, **options}
        driver = FitDriver(NestedSamplerFit, problem=problem, monitors=list(monitors), abort_test=abort, **options)
        driver.fit(fit_state=state)
        return driver.fitter.nested_sampler, driver.fitter.state

    def check(sampler, start):
        """The run continued from iteration *start* and converged on the evidence."""
        results = sampler.results
        assert results.niter > start
        assert results.batch_nlive[0] == 100
        assert abs(results.logz[-1] - logz) < 4 * results.logzerr[-1]

    # Runs with the default dlogz meet the stopping criteria after the initial
    # run; a smaller dlogz needs batches, which are capped by steps.

    # (a) aborted in the initial run; pop is ignored on resume
    sampler, state = run(phase=Phase.INBASE)
    assert sampler.internal_state == Phase.INBASE and "live_u" in state.sampler_state
    assert NestedSamplerFit.max_steps(problem, {"pop": -50}, state) == state.results.niter + 20000 + 100 + 1
    check(run(state, pop=-50)[0], state.results.niter)

    # (b) aborted in a batch
    sampler, state = run(phase=Phase.INBATCH, dlogz=0.25)
    assert sampler.internal_state == Phase.INBATCH and "live_u" not in state.sampler_state
    check(run(state, dlogz=0.25, steps=1000)[0], state.results.niter)

    # (c) complete, then refined
    sampler, state = run()
    check(run(state, dlogz=0.25, steps=1000)[0], state.results.niter)

    # (d) from a checkpoint taken during the initial run
    checkpoints = []

    def receive(event):
        # skip the initial state, which is None for a new fit
        if event["message"] == "uncertainty_update" and event["fit_state"] is not None:
            checkpoints.append(event["fit_state"])

    EVT_FIT_PROGRESS.connect(receive)
    try:
        run(monitors=[DreamMonitor(problem, method="ns", rate=0.05)])
    finally:
        EVT_FIT_PROGRESS.disconnect(receive)
    state = next(state for state in checkpoints if "live_u" in state.sampler_state)
    check(run(state)[0], state.results.niter)

    # refused when the parameters change, so starting again
    sampler, state = run(phase=Phase.INBASE)
    state.labels = ["a", "b"]
    with pytest.warns(UserWarning, match="parameters have changed"):
        assert run(state, steps=10)[0].it < state.results.niter
