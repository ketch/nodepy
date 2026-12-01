"""
This module enables exact computation in NodePy by introducing functions
that understand numpy arrays of floats or symbolic objects.
"""
import sympy
import numpy as np

dtypes = {'exact': object, 'numeric': np.float64}

def normalize(*arrays):
    """
    For symbolic arrays, converts all non-symbolic entries to sympy types.
    """
    for array in arrays:
        if array is None: continue
        if is_exact(array):
            onedarray=array.reshape(-1)
            for i,elem in enumerate(onedarray):
                if not isinstance(elem,sympy.Basic):
                    onedarray[i]=sympy.S(elem)
    if len(arrays)==1: return arrays[0]
    else: return arrays


class poly1d(np.poly1d):
    """
    A numpy.poly1d whose string form also works when the coefficients are
    SymPy objects.  (numpy.poly1d formats each coefficient with
    f'{c:.4g}', which SymPy numbers do not support.)

    Numerical coefficients are printed as floating-point numbers, like
    numpy.poly1d does; coefficients that contain symbols are printed by SymPy.
    """
    def __str__(self):
        if not is_exact(self.coeffs):
            return super(poly1d, self).__str__()
        try:
            coeffs = np.array([complex(c) for c in self.coeffs])
        except TypeError:   # Coefficients contain free symbols
            x = sympy.Symbol(self.variable)
            n = len(self.coeffs) - 1
            return str(sum(c*x**(n-k) for k, c in enumerate(self.coeffs)))
        if np.all(coeffs.imag == 0):
            coeffs = coeffs.real
        return str(np.poly1d(coeffs, variable=self.variable))


def is_exact(*arrays):
    """
    True if any of the arrays holds exact (SymPy) values, i.e. has dtype
    object.  Arguments that are None are ignored.

    **Examples**::

        >>> import numpy as np, sympy
        >>> from nodepy import snp
        >>> snp.is_exact(np.array([1., 2.]))
        False
        >>> snp.is_exact(np.array([1., 2.]), np.array([sympy.Rational(1, 2)]))
        True
    """
    return any(np.asarray(x).dtype == object for x in arrays if x is not None)


def has_floats(*arrays):
    """
    True if any entry of the arrays is a floating-point number: a Python or
    NumPy float, a SymPy Float, or a SymPy expression containing one.
    Unlike :func:`is_exact`, this looks at the entries rather than the dtype,
    so it also detects SymPy Floats stored in arrays with dtype object.
    Arguments that are None are ignored.

    **Examples**::

        >>> import numpy as np, sympy
        >>> from nodepy import snp
        >>> snp.has_floats(np.array([sympy.Rational(1, 2)], dtype=object))
        False
        >>> snp.has_floats(np.array([sympy.Float(0.5)], dtype=object))
        True
        >>> snp.has_floats(np.array([1., 2.]))
        True
    """
    for x in arrays:
        if x is None:
            continue
        for v in np.asarray(x, dtype=object).flat:
            if isinstance(v, (float, np.floating)):
                return True
            if isinstance(v, sympy.Basic) and v.has(sympy.Float):
                return True
    return False


def to_float(x):
    """
    Return a new floating-point (numpy.float64) array with the values of x.

    Raises TypeError if some entry cannot be converted to a real
    floating-point number, for instance because it contains a free symbol.

    **Examples**::

        >>> import numpy as np, sympy
        >>> from nodepy import snp
        >>> snp.to_float(np.array([sympy.Rational(1, 4), sympy.sqrt(4)]))
        array([0.25, 2.  ])
        >>> snp.to_float(np.array([sympy.Symbol('x')]))
        Traceback (most recent call last):
          ...
        TypeError: Cannot convert expression to float
    """
    return np.array(x, dtype=np.float64)


def to_float_poly1d(p):
    """
    Return the polynomial p with floating-point coefficients.  A polynomial
    whose coefficients are not exact is returned unchanged.

    Raises TypeError if some coefficient cannot be converted to a real
    floating-point number.

    **Examples**::

        >>> import numpy as np, sympy
        >>> from nodepy import snp
        >>> p = snp.poly1d(np.array([sympy.Rational(1, 2), 1], dtype=object))
        >>> snp.to_float_poly1d(p)
        poly1d([0.5, 1. ])
    """
    if not is_exact(p.coeffs):
        return p
    return np.poly1d(to_float(p.coeffs), variable=p.variable)


def maximum(values):
    """
    Return the largest of the values, without converting it.

    The values are compared as floating-point numbers, because SymPy cannot
    always decide inequalities between exact expressions.  Raises TypeError
    if some value cannot be converted to a real floating-point number.

    **Examples**::

        >>> import sympy
        >>> from nodepy import snp
        >>> snp.maximum([sympy.sqrt(2), sympy.Rational(3, 2), 1.])
        3/2
    """
    return max(values, key=float)


def max_abs(values):
    """
    Return the largest of the absolute values of the given values.

    The comparison is done as in :func:`maximum`, and the result is not
    converted, so it is exact for exact values.

    **Examples**::

        >>> import sympy
        >>> from nodepy import snp
        >>> snp.max_abs([sympy.Rational(-3, 2), sympy.sqrt(2)])
        3/2
    """
    return maximum([abs(v) for v in values])


def is_zero(x):
    """
    True if x is zero.  Unlike x == 0, this is also True for a SymPy Float
    zero, which SymPy does not consider equal to the integer 0.
    """
    if isinstance(x, sympy.Basic):
        return x.is_zero is True
    return x == 0


def ones(n,mode='exact'):
    return normalize(np.ones(n,dtype=dtypes[mode]))

def eye(n,mode='exact'):
    return normalize(np.eye(n,dtype=dtypes[mode]))

def tri(n,mode='exact'):
    x = np.array(1*(np.tri(n)>0),dtype=dtypes[mode])
    x = normalize(x)
    return x

def solve(A,b):
    """Solve Ax = b.
        If A holds exact values, solve exactly using sympy.
        Otherwise, solve in floating-point using numpy.
    """
    if is_exact(A):
        Asym=sympy.Matrix(A)
        bsym=sympy.Matrix(b)
        # Silly sympy makes row vectors when we want a column vector:
        if bsym.shape[0]==1:
            bsym = bsym.T
        if Asym.is_lower: # Take advantage of structure to solve quickly
            xsym=sympy.zeros(*b.shape)
            xsym = Asym.lower_triangular_solve(bsym)
        else: # This is slower:
            xsym = Asym.LUsolve(bsym)

        xsym = sympy.matrix2numpy(xsym)
        if len(b.shape)>1:
            shape = [A.shape[1],b.shape[0]]
        else:
            shape = [A.shape[1]]
        return np.reshape(xsym,shape)
    else:
        return np.linalg.solve(A,b)

def linspace(start,stop,num=50,endpoint=True,retstep=False):
    "This doesn't generally work as desired."
    return normalize(np.linspace(start,stop,num,endpoint,retstep))

def arange(start,stop=None,step=None,mode='exact'):
    return normalize(np.arange(start,stop,step,dtype=dtypes[mode]))

def zeros(shape, mode='exact'):
    return normalize(np.zeros(np.array(shape).astype(int), dtype=dtypes[mode]))

def diag(v, k=0):
    return normalize(np.diag(v,k))

def poly(A,mode='exact'):
    if mode=='exact': return sympy.berkowitz

def norm(x):
    if is_exact(x):
        from sympy import sqrt
        return sqrt(np.sum(x**2))
    else:
        return np.sqrt(float(np.sum(x**2)))

def array(x):
    return np.array(x,dtype=object)

def simplify(x):
    shape = x.shape
    x = list(map(sympy.simplify, x.reshape(-1)))
    return np.reshape(x,shape)

def printable(num,digits=3,return_zero=False,return_one=True):
    if num==0:
        if return_zero: return '0'
        else: return ''
    elif num==1 and return_one==False:
        return ''
    elif num==-1 and return_one==False:
        return '-'
    # Surprisingly, sympy does not handle these cases
    elif num == np.inf:
        return r'\infty'
    elif num == -np.inf:
        return r'-\infty'
    if isinstance(num,float):
        return '%.3f' % num
    else:
        from sympy.printing import latex
        return latex(num)
