import marimo

__generated_with = "0.16.1"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    # Array Calculus

    In this assignment, you will practice thinking in arrays more directly by understanding the derivative of a function in a different way than what you are used to. 

    ## Background: Derivatives
    Recall that the derivative of a function $f$ at a point $x$ is defined as the limit: $$\begin{aligned}
      f'(x) = \frac{df}{dx}(x) = Df(x) &\equiv \lim_{h \to 0} \frac{f(x+h) - f(x)}{(x + h) - x} \\
      &= \lim_{h\to 0} \frac{f(x) - f(x - h)}{x - (x - h)} \\
      &= \lim_{h \to 0} \frac{f(x+h) - f(x-h)}{(x+h)-(x-h)}
    \end{aligned}$$

    Note that the notation for the derivative is written in three different ways above. The prime notation $f'(x)$ is based on Newton's original overdot notation $\dot{f}(x)$ and is most compact; the fraction notation $df/dx$ was later preferred by Leibniz to recall the definition as the limit of a fraction; the modern operator notation $Df$ more clearly indicates that $D$ is a differential operator that transforms the function $f$, after which the new function $(Df)$ is evaluated at the point $x$. Importantly, the derivative $D$ is a _linear operator_, meaning that it satisfies $D(\alpha f + \beta g) = \alpha Df + \beta Dg$ for any constants $\alpha,\beta$ and functions $f,g$. As you may recall from linear algebra, any linear operator can be written as a _matrix_. We will be understanding how to think of the differential operator $D$ numerically as a matrix. 

    Note also that the derivative is defined via a limit above using three distinct difference ratios. The first compares a later point $(x+h)$ to the current point $x$, so is called a "forward difference." The second compares the current point $x$ to a previous point $(x-h)$ so is called a "backward difference." The third compares a later point $(x+h)$ to a previous point $(x-h)$ so is called a "central difference." In the limit that $h\to 0$ these three definitions coincide (for well-behaved functions $f(x)$). However, on a computer we are unable to take this formal limit in order to compute approximations to a derivative, since that would take infinite memory and time to compute. As a result, the particular definition we use to approximate the derivative becomes important. When we approximate derivatives using small-but-noninfinitesimal $h$, we call the approximation a *finite difference*.

    The central difference is more accurate than either the forward or backward difference, so should be used whenever both forward and backward nearby points of the function are available. To see why this is so, recall the definition of a _Taylor expansion_ of a function evaluated a small distance $h$ away from a particular point $x$: 
    $$f(x+h) = f(x) + f'(x)h + f''(x)h^2/2 + \cdots + f^{(n)}(x)h^n/n! + \cdots.$$
    Applying this expansion to a forward difference yields: $$\frac{f(x+h) - f(x)}{h} = f'(x) + f''(x)h/2 + \cdots$$
    Thus the lowest-order _error_ of the forward difference compared to the exact derivative is _first order_ in the small distance $h$. The backward difference is similarly accurate to _first order_ in $h$. In contrast, the central difference yields:
    $$\frac{f(x+h) - f(x-h)}{2h} = f'(x) + f'''(x)h^2/3! + \cdots$$
    The lowest-order error is for the central difference is _second order_ in $h$, since the first-order error cancels! Since $h^2 < h$ for $h<1$, this means that the central difference is more accurate for any choice of small $h<1$ and should be used whenever possible in a numerical approximations.

    ## Specification

    ### Implementation Module

    1. Start editing the main python module file for the package ```src/array_calculus/__init__.py```, formatted appropriately using the module template.
    1. In the module file, create a new class ```Domain``` with a constructor method ```.__init__(self, bounds, n)``` with an argument ```bounds``` that should be a tuple ```(xmin, xmax)``` of two values specifying the boundary points of an interval, and ```n``` that should be an integer specifying the number of points inside the interval. Have the constructor create the attribute ```self.x``` using ```numpy.linspace``` so that it is an array of ```n``` points in the interval ```bounds```. Store both ```bounds``` and ```n``` as attributes as well for posterity. Create an attribute ```self.dx``` that stores the distance between two consecutive points. Create a placeholder attribute ```self.D``` with initial value ```None```. Create an attribute ```self.fs``` that is initially an empty dictionary.
    1. Create a method ```.sample(self,f,label=None)``` that takes a (vectorized) function `f`, applies it to the stored domain array `self.x` to create a discrete function approximation array ```f_approx```, stores the resulting approximation array in the dictionary ```self.fs``` with key `label` (if `label` is not `None`), and returns a tuple ```(f_approx, f)``` of that approximation array and the original function that was being sampled. The approximation array should have the form $[f_0, \ldots, f_{n-1}]$ where $f_i = f(x_i)$ and $x_i = \text{self.x[i]}$.
    1. Create a method ```.gradient(self, regen=False)``` that defines a central finite difference linear operator for the point domain `self.x` represented by a 2-dimensional matrix, stores that matrix in `self.D`, and returns the matrix. That is, use the information in `self.x` and `self.dx` to define a two-dimensional numpy array $self.D$ of dimension $n\times n$ that will correctly produce the finite difference derivative when applied to a discretely sampled function `f`. If the keyword `regen` is `False` and `self.D` is not `None`, just return the previously generated matrix. If the keyword `regen` is `True`, recreate the matrix from scratch to replace `self.D`. Done correctly, given a discrete function approximation `f` created by ```.sample```, applying the central difference matrix to `f` as a matrix product, `self.D @ f`, should yield a new $n$-dimensional array $Df = [(Df)_0, \ldots, (DF)_{n-1}]$ with interior points: $(Df)_i = \frac{f_{i+1} - f_{i-1}}{2dx}.$ (For the boundary points, use the appropriate forward or backward finite difference formula instead of the central difference formula above, since there is not enough information at the boundary to compute the central difference. Note that the numpy matrix product operation is ```@```, as opposed to ```*```, which performs vectorized component-wise products.) (Instructive challenge: Try to use built-in features of numpy like `np.ones` and `np.diag` to avoid explicit for loops---see if you can define the derivative matrix entirely using clever manipulation of array features, rather than cumbersome and slow for-loops.) (Helpful hint: Discuss together and write your matrix out on the white board or paper first before coding so that you know what you are trying to code before you start writing code.)
    1. Write a method ```.resample(self, n)``` that resets the number of points `self.n` and regenerates `self.x`, `self.dx`, `self.D`, and all the function approximations in `self.fs` accordingly with the new number of points in the domain.

    ### Tests

    1. Add the `pytest` dependency to the current library repository by running ```uv add pytest``` in the main repository directory.
    2. Write tests of your implementation in the test file ```tests/test_array_calculus.py``` and make sure the tests work as you expect when you execute ```uv run pytest``` in the main repository directory. Make sure you have tests for all features of your class to ensure it behaves correctly. Hint: use the features in [`numpy.testing`](https://numpy.org/doc/stable/reference/routines.testing.html) to compare finite-precision float values as needed, since exact equality does not work for floating-point values.

    ### Notebook and Examples

    1. Add the `matplotlib` dependency to the current library repository by running ```uv add matplotlib``` in the main repository directory.
    2. Create a new [Marimo](https://marimo.io/) notebook, ```calculus.py```, using ```uv run marimo edit calculus.py``` in the main repository directory.
    3. In the notebook, describe the problem of creating a derivative matrix in Markdown cells, describe what the form of the derivative matrix should look like using $\LaTeX$ code.
    4. Import your module in the notebook, in a cell at the bottom to keep things tidy. Marimo works differently than Jupyter since it is reactive: all cells are always evaluated together self-consistently, so the order of cells is no longer critical. Thus, you can put definition cells in an appendix at the end of the notebook to keep the flow tidier.
    5. Demonstrate your solution in code cells by plotting the following test functions and their first few derivatives using `matplotlib`: $f(x) = x^2$, $s(x) = \sin(x)$, and $g(x) = \exp(-x^2/2)/\sqrt{2\pi}$. (Plot the exact derivatives on the same plot with dashed gray lines, as a visual comparison.)
    6. Show the effect of undersampling the domains with too few points `n` in the domain, and show that increasing the number of points `n` increases the accuracy of the resulting derivatives. For each function, make a separate plot of the function and its derivative together, with an appropriate legend labeling the curves. Title each plot in an informative way. (You should write your plotting code in the ```array_calculus.py``` module to be tidy, then import that module and run the appropriate functions in the notebook to generate the desired plots.) 
    1. Compare your method of computing the derivative of a function $f$ to the function `numpy.gradient` built into numpy. Discuss in your notebook.
    1. Does squaring your derivative matrix (i.e., ```self.D @ self.D```) correctly give you the matrix you expect for the second-order derivative? How can you prove whether it does or not? Show in your notebook.
    """
    )
    return


@app.cell
def _():
    import marimo as mo
    return (mo,)


if __name__ == "__main__":
    app.run()
