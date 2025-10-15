import marimo

__generated_with = "0.16.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    We know that $$(D\vec{f}) = \begin{bmatrix} \frac{(f_1 - f_0)}{dx}  \\ \frac{(f_2-f_0)}{2dx} \\ \vdots \\ \vdots \\ \vdots  \\ \frac{(f_{N-1} - f_{N-2})}{dx}\end{bmatrix}$$ Where the first element is a forward difference, where it is required to take only from the variable after it, the second element to the second to last element in the matrix are central difference which is the most accurate and takes the previous variable and the next variable, and finally the last element is backward difference which can only take from the variable before it. Now, to make this matrix, we have to multiply $\vec f$ by $D$, but we don't know D, that's what we are trying to find. We know that $\vec f$ is:
    $$\begin{bmatrix} f_0 \\ f_1 \\ f_2 \\ \vdots \\ \vdots \\ f_{n-1}\end{bmatrix}$$
    So now we look at the matrix that would cause $\vec{f}$ to become $D \vec{f}$ and we see that:
    $$\begin{bmatrix} 
    -\frac{1}{dx} & \frac{1}{dx} & 0 \\ -\frac{1}{2dx} & 0 & \frac{1}{2dx} \\ \vdots & \vdots & \vdots
    \end{bmatrix} \begin{bmatrix} f_0 \\ f_1 \\ f_2 \\ \vdots \end{bmatrix}  = \begin{bmatrix} -\frac{1}{dx} f_0 + \end{bmatrix}= \begin{bmatrix} \frac{(f_1-f_0)}{dx} \\ \frac{(f_2-f_0)}{2dx} \\ \vdots \end{bmatrix}$$
    We can then simplify the D variable by pulling $\frac{1}{2dx}$ out from the matrix and identify the pattern required which looks like so:
    $$D = \frac{1}{2dx} \begin{bmatrix} -2 & 2 & 0 & 0 & 0 & \dots \\
    -1 & 0 & 1 & 0 & 0 \dots \\ 0 & -1 & 0 & 1 & 0 & 0 \dots \\ 0 & 0 & -1 & 0 & 1 & 0 \dots \\ \vdots & \vdots & \vdots & \vdots  & \vdots & \vdots \\ 0 & 0 & \dots & -1 & 0 & 1 \\ 0 & 0 & \dots &0 & -2 & 2\end{bmatrix}$$
    """
    )
    return


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _():
    import array_calculus
    import matplotlib.pyplot as plt
    import numpy as np
    return array_calculus, np, plt


@app.cell
def _(array_calculus, np, plt):
    #for x^2:
    domain = array_calculus.Domain((-5,5), 100)
    D = domain.gradient()
    f = domain.sample(lambda x: x**2)[0] #returns tuple of f_approx which is the array of sampled values and f which is the original function, [0] grabs the first elemnt of the tuple (which is f_approx)
    plt.plot(domain.x, f, label='x^2')
    plt.plot(domain.x, D @ f, label="derivative") # the '@' is just a python operation of multiplying matrices
    plt.legend()
    plt.show()

    #for sin(x):
    domain = array_calculus.Domain((-np.pi, np.pi), 100)
    D = domain.gradient()
    f = domain.sample(lambda x: np.sin(x))[0]
    plt.plot(domain.x, f, label='sin(x)')
    plt.plot(domain.x, D @ f, label="derivative")
    plt.legend()
    plt.show()

    #for g(x)
    domain = array_calculus.Domain((-5,5),100)
    D = domain.gradient()
    f = domain.sample(lambda x: np.exp(-x**2/2) / np.sqrt(2*np.pi))[0]
    plt.plot(domain.x, f, label='g(x)')
    plt.plot(domain.x, D @ f, label="derivative")
    plt.legend()
    plt.show()
    return


@app.cell
def _(array_calculus, np, plt):

    #x^2 with a different n
    for n in [10, 100]: #10 is under sampled, 100 is a lot of sampling
        domain_diff = array_calculus.Domain((-5, 5), n)
        D_diff = domain_diff.gradient()
        f_diff = domain_diff.sample(lambda x: x**2)[0]
        plt.plot(domain_diff.x, f_diff, label=f'x^2, n={n}', linestyle='--')
        plt.plot(domain_diff.x, D_diff @ f_diff, label=f'derivative, n={n}')
    plt.title('x^2 and derivative with a diff n')
    plt.legend()
    plt.show()

    #sin(x) with a different n
    for n in [10, 100]:
        domain_diff = array_calculus.Domain((-np.pi, np.pi), n)
        D_diff = domain_diff.gradient()
        f_diff = domain_diff.sample(lambda x: np.sin(x))[0]
        plt.plot(domain_diff.x, f_diff, label=f'sin(x), n={n}', linestyle='--')
        plt.plot(domain_diff.x, D_diff @ f_diff, label=f'derivative, n={n}')
    plt.title('sin(x) and derivative with a diff n')
    plt.legend()
    plt.show()

    #g(x) with a different n
    for n in [10, 100]:
        domain_diff = array_calculus.Domain((-5, 5), n)
        D_diff = domain_diff.gradient()
        f_diff = domain_diff.sample(lambda x: np.exp(-x**2/2) / np.sqrt(2*np.pi))[0]
        plt.plot(domain_diff.x, f_diff, label=f'g(x), n={n}', linestyle='--')
        plt.plot(domain_diff.x, D_diff @ f_diff, label=f'derivative, n={n}')
    plt.title('g(x) and derivative with a diff n')
    plt.legend()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""Compare to numpy.gradient:""")
    return


@app.cell
def _(array_calculus, np, plt):
    domain_comp = array_calculus.Domain((0, 2*np.pi), 100)
    f_comp = domain_comp.sample(lambda x: np.sin(x))[0]
    D_comp = domain_comp.gradient()
    my_derivative = D_comp @ f_comp
    numpy_derivative = np.gradient(f_comp, domain_comp.dx)
    plt.plot(domain_comp.x, my_derivative, label='My method')
    plt.plot(domain_comp.x, numpy_derivative, label='numpy.gradient', linestyle='--')
    plt.legend()
    plt.title('Comparison of methods')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""Both of the methods are putting out pretty identical outputs, which means that our implementation matches numpy's approach.""")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""Second derivative:""")
    return


@app.cell
def _(array_calculus, np, plt):
    domain_second = array_calculus.Domain((0, 2*np.pi), 100)
    f_second = domain_second.sample(lambda x: np.sin(x))[0] # second derivative is -sin(x) i think lol
    D_second = domain_second.gradient()
    second_der = D_second @ D_second @ f_second
    #expected second derivative
    expected = -np.sin(domain_second.x)
    #plot
    plt.plot(domain_second.x, second_der, label='D @ D @ f')
    plt.plot(domain_second.x, expected, label='Expected: -sin(x)', linestyle='--')
    plt.legend()
    plt.title('Testing the second derivative')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""Yes square the derivative matrix does give the second order derivative patrix. We went ahead and proved this by testing the function sin(x) which has a second derivative of -sin(x). We get to see that when we apply D @ D to our sin(x) then the result is matching -sin(x).""")
    return


if __name__ == "__main__":
    app.run()
