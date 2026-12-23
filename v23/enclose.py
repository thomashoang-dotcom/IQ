import math
def enclosure(x,k):
    """Directed integer enclosure of 2^96 x^(k/65536) by dyadic bisection."""
    assert 32768<=k<=98304
    def edge(i):
        a,b=x.as_integer_ratio()
        n,d=a**i<<192,b**i
        u=math.isqrt(n//d)
        return u,u+int(u*u*d<n)
    l,r=32768,98304
    a,b=edge(1),edge(3)
    while k not in (l,r):
        m=(l+r)//2
        mid=(math.isqrt(a[0]*b[0]),1+math.isqrt(a[1]*b[1]))
        if k<=m:r,b=m,mid
        else:l,a=m,mid
    return a if k==l else b
