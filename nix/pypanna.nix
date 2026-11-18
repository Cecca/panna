{
  lib,
  rev,
  buildPythonPackage,
  scikit-build-core,
  nanobind,
  cmake,
  ninja,
  git,
  eigen,
  numpy,
  h5py,
  pandas,
  scikit-learn,
  numba,
  requests,
  tqdm,
  fast-hdbscan,
  aida-data,
}:
buildPythonPackage {
  pname = "pypanna";
  version = "0.1.0";
  pyproject = true;
  # Only the files the wheel build actually reads: everything else in
  # CMakeLists.txt sits behind `if (NOT SKBUILD)`. Keeping `results/`
  # (20MB, churns constantly) out of the source means editing scripts
  # or committing experiment output no longer triggers a full rebuild.
  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../CMakeLists.txt
      ../pyproject.toml
      ../README.md
      ../LICENSE
      ../include
      ../external
      ../python
    ];
  };
  GIT_COMMIT_HASH = rev;

  # scikit-build-core drives CMake itself, so disable the cmake setup hook:
  # https://discourse.nixos.org/t/building-python-package-with-scikit-build-core-and-cmake-dependencies-die-python/69665/2
  dontUseCmakeConfigure = true;
  dontUseCmakeBuild = true;
  dontUseCmakeInstall = true;

  build-system = [scikit-build-core nanobind];
  nativeBuildInputs = [cmake ninja git];
  buildInputs = [eigen];
  dependencies = [numpy h5py pandas scikit-learn numba requests tqdm fast-hdbscan aida-data];

  doCheck = false;
}
