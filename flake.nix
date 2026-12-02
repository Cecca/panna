{
  description = "PANNA: Playground for Approximate Nearest Neighbor Algorithms";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  inputs.flake-utils.url = "github:numtide/flake-utils";
  inputs.sigmod-hdbscan = {
    url = "github:FrancescoMonaco/hdbscan";
    inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs = {
    self,
    nixpkgs,
    flake-utils,
    sigmod-hdbscan,
  }:
    flake-utils.lib.eachDefaultSystem (
      system: let
        # Our own and patched Python packages, added to every Python package set.
        pythonOverlay = final: prev: {
          pythonPackagesExtensions =
            prev.pythonPackagesExtensions
            ++ [
              (pyfinal: pyprev: {
                # Patched pynndescent that counts the number of metric distance
                # evaluations performed during NNDescent graph construction and
                # querying (this is the subroutine fast_hdbscan uses for
                # non-euclidean / high-dimensional metrics). The patch exposes
                # `pynndescent.distance_count()` and `pynndescent.reset_distance_count()`.
                pynndescent = pyprev.pynndescent.overridePythonAttrs (old: {
                  # patches = (old.patches or []) ++ [./patches/pynndescent-count-distances.patch];
                  doCheck = false;
                });

                # These are rebuilt locally (not in the binary cache) and their
                # pytest suites are very slow; skip the tests.
                narwhals = pyprev.narwhals.overridePythonAttrs (_: {doCheck = false;});
                sqlframe = pyprev.sqlframe.overridePythonAttrs (_: {doCheck = false;});
                databricks-sql-connector = pyprev.databricks-sql-connector.overridePythonAttrs (_: {doCheck = false;});
                scikit-learn = pyprev.scikit-learn.overridePythonAttrs (_: {doCheck = false;});

                fast-hdbscan = pyfinal.callPackage ./nix/fast-hdbscan.nix {};
                densired = pyfinal.callPackage ./nix/densired.nix {};
                aida-data = pyfinal.callPackage ./nix/aida-data.nix {};
                hssl = pyfinal.callPackage ./nix/hssl.nix {};
                mlpack = pyfinal.callPackage ./nix/pymlpack.nix {};
                sigmod-hdbscan = sigmod-hdbscan.packages.${system}.default;
                pypanna = pyfinal.callPackage ./nix/pypanna.nix {rev = self.rev or "dirty";};
              })
            ];
        };

        pkgs = import nixpkgs {
          inherit system;
          overlays = [pythonOverlay];
        };
        python = pkgs.python312;

        # Runtime packages shared by the container and the dev shell.
        runtimePackages = ps:
          with ps; [
            numpy
            pandas
            polars
            pyarrow
            h5py
            tqdm
            requests
            scipy
            scikit-learn
            matplotlib
            certifi
            filelock
            icecream
            fast-hdbscan
            densired
            aida-data
            huggingface-hub
            hssl
            mlpack
          ]
          # not inside `with`: the bare name would resolve to the flake input
          ++ [ps.sigmod-hdbscan];

        # The Python interpreter with pypanna and everything the scripts need.
        python-interpreter = python.withPackages (ps: runtimePackages ps ++ [ps.pypanna]);

        # For the dev shell: no pypanna (installed editable instead), plus
        # what's needed to build it and some notebook extras.
        dev-python = python.withPackages (ps:
          runtimePackages ps
          ++ (with ps; [
            scikit-build-core
            nanobind
            build
            seaborn
            umap-learn
          ]));

        # A script that streams a Docker image archive to stdout. This avoids
        # both the VM used by singularity-tools and writing the full image to
        # the Nix store; `just container` converts the stream into a .sif.
        docker-image = pkgs.dockerTools.streamLayeredImage {
          name = "panna";
          tag = "latest";
          contents = [
            python-interpreter
            pkgs.cacert
            pkgs.coreutils-full
            pkgs.bashInteractive # apptainer needs /bin/sh
          ];
          config = {
            Entrypoint = ["${python-interpreter}/bin/python"];
            Env = [
              "SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
              "PATH=/bin"
            ];
          };
        };
      in {
        packages.default = python.pkgs.pypanna;
        packages.docker-image = docker-image;
        packages.python = python-interpreter;

        devShells.default = (pkgs.mkShell.override {stdenv = pkgs.clangStdenv;}) {
          # The venv is layered over the Nix Python environment
          # (--system-site-packages), so all the Nix packages are importable
          # while pypanna itself can be `pip install -e .`'d into it (see the
          # Justfile). Delete .venv after changing the Python version.
          shellHook = ''
            if [ ! -d .venv ]; then
              ${dev-python}/bin/python -m venv --system-site-packages .venv
            fi
            source .venv/bin/activate
          '';

          packages = with pkgs; [
            dev-python

            # C++ toolchain and libraries
            cmake
            bear # To generate compile_commands.json files
            clang-tools
            llvmPackages.openmp
            llvmPackages.libcxx
            catch2_3
            eigen
            hdf5
            highfive
            nanobench

            # debugging and profiling
            lldb
            rr
            gdbgui
            valgrind
            samply

            # misc
            just
            sqlite-interactive
            hl-log-viewer # hl
          ];

          NIX_ENFORCE_NO_NATIVE = false;
        };
      }
    );
}
