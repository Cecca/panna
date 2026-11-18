{
  buildPythonPackage,
  fetchPypi,
  setuptools,
  wheel,
  numba,
  numpy,
  pynndescent,
  scikit-learn,
}:
buildPythonPackage rec {
  pname = "fast_hdbscan";
  version = "0.3.2";
  pyproject = true;
  src = fetchPypi {
    inherit pname version;
    hash = "sha256-JI4JIC7aBNpLhN2BnePMcURpkSIFu0R61McTbbWA8gU=";
  };
  # The upstream pyproject.toml uses the PEP 639 SPDX string form
  # (license = "BSD-2-Clause"), which older setuptools rejects.
  # Rewrite it to the legacy table form so the build succeeds.
  postPatch = ''
    substituteInPlace pyproject.toml \
      --replace-fail 'license = "BSD-2-Clause"' 'license = {text = "BSD-2-Clause"}'
  '';
  # Local patch: add an `exact` boolean parameter (default False) to
  # `compute_minimum_spanning_tree`. When True it forces the exact
  # KD-tree MST for high-dimensional euclidean data instead of the
  # newer, approximate pynndescent (NNDescent) path.
  patches = [../patches/fast-hdbscan-exact-mst.patch];
  build-system = [setuptools wheel];
  dependencies = [numba numpy pynndescent scikit-learn];
  doCheck = false;
}
