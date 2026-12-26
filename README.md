# Ports and the Floquet wave vector: a coax-fed patch antenna

Example for an issue of [Palace](https://github.com/awslabs/palace). A patch antenna at 10 GHz in a cell of half a wavelength, perfect metal on a lossless substrate, fed by a 50 Ω coax. All power has to leave through the coax port or the Floquet port.

    python scan.py --palace <path of palace>                          # E-plane, wave port
    python scan.py --palace <path of palace> --port lumped            # coaxial lumped port
    python scan.py --palace <path of palace> --phi 90                 # H-plane
    python scan.py --palace <path of palace> --angles 0 --full-turn   # the wave vector plus 2π/D, which is the same array

Power missing in the E-plane:

| Scan angle | wave port, main | wave port, fixed | lumped port, main | lumped port, fixed |
|---|---|---|---|---|
| 0° | 0.01 % | 0.01 % | 0.04 % | 0.04 % |
| 30° | 1.08 % | 0.02 % | 1.12 % | 0.05 % |
| 50° | 2.81 % | 0.02 % | 2.85 % | 0.07 % |
| 60° | 4.64 % | 0.03 % | 4.69 % | 0.09 % |

With `--full-turn` at 0°, 12.7 % is missing on main, and 0.01 % with the fix.

- `patch.msh` is the mesh of all these numbers, made by `patch_mesh.py`. The elements have second order, and so have the solutions. With third-order solutions, main misses 2.5 % at 50°.
- The loss depends on the feed, too: with 12 mm of coax instead of 6 mm it is 1.4 % at 60° on main.
- `lines_mesh.py` makes the straight coax and the bend of `lines.png`: 21.2 GHz, wave ports on attributes 11 and 12, metal on 13, no periodic walls (`"BoundaryPairs": []`).

main is 95d5fd0a, the fix is the branch `wave-port-scan-phase` of this fork.
