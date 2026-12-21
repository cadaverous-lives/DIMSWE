"""Checks for known bugs in Firedrake's dependencies, used to mark the affected tests as expected failures.

Each check tests for the bug itself (by feature, not by version number), so the marks lift
themselves once a fixed version is installed. Every check has an entry in TODO.md saying what to
revisit.
"""
import functools


@functools.lru_cache(maxsize=None)
def finat_bdm_cube_assembly_broken():
    """True if forms on BDMCE/BDMCF spaces fail to compile with this FInAT.

    FInAT commit 82e8599a (firedrakeproject/fiat#336, 2026-12-18) made FiatElement.basis_evaluation
    ask has_pointwise_dual_basis, which builds the dual basis. FIAT's BDMCE and BDMCF have a dual set
    of None nodes, and has_pointwise_dual_basis catches only NotImplementedError, so it raises
    AttributeError ('NoneType' object has no attribute 'deriv_dict'). That breaks every TSFC
    kernel with a BDMCE/BDMCF argument or coefficient: assembly, not just interpolation. The
    serendipity family 'S' uses them for H(curl) and H(div) in 2D (dimswe.meshes.family_elements).

    The check tabulates the FInAT element directly (basis_evaluation at one point), the call that
    TSFC makes, so it needs no kernel compilation and is not fooled by a kernel cache: a cached
    kernel lets an affected test pass, which is why the marks on the de Rham tests are not strict.
    """
    import finat
    from FIAT.reference_element import UFCQuadrilateral
    from finat.point_set import PointSet
    element = finat.BrezziDouglasMariniCubeEdge(UFCQuadrilateral(), 1)
    try:
        element.basis_evaluation(0, PointSet([[0.25, 0.5]]))
    except AttributeError:
        return True
    return False


BDM_CUBE_REASON = ("FInAT has_pointwise_dual_basis raises AttributeError for BDMCE/BDMCF "
                   "(firedrakeproject/fiat#336), so kernels on these spaces fail to compile; see TODO.md")
