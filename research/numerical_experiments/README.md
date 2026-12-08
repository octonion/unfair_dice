# Exploratory moment calculations

These files are not proof certificates and are not used by either support theorem.
The final LP outer bound was approximately 1.24557 with a negative moment-matrix eigenvalue.
The direct and quotient SDP candidates targeted overlap 1.05 and retained nonzero constraint violations.
No feasible P4 witness or infeasibility certificate was obtained.

The Python scripts require NumPy and SciPy. The C bridge was compiled against SuperSCS bundled with CasADi in the working environment. It must be compiled against a compatible installation before rerunning the direct solver; no machine-specific shared library is included.
To generate setup data, run p4_experiment.py --export. The quotient formulation additionally uses p4_face_reduce.py.
The setup pickle and temporary numerical iterates are not needed for the exact theorem verifiers.

The experiments use polynomial utilities from the [October verifier](../moments/verify_square_positive.py). Both earlier witnesses are in [moments](../moments/). Load only setup files generated locally by the experiment scripts.
