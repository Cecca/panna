# aida-data (https://pypi.org/project/aida-data/): downloads and preprocesses
# the datasets shared across the AIDA lab projects. Not in nixpkgs; pure
# Python, so we install the published wheel directly.
{
  buildPythonPackage,
  fetchPypi,
  h5py,
  numpy,
  pandas,
  pyarrow,
  requests,
  scikit-learn,
  tqdm,
  xlrd,
}:
buildPythonPackage rec {
  pname = "aida_data";
  version = "0.4.1";
  format = "wheel";
  src = fetchPypi {
    inherit pname version format;
    dist = "py3";
    python = "py3";
    hash = "sha256-ij4yoZwMo77WDTqvNsVT7LyxtvTmX+0RJPRAwlJyXno=";
  };
  dependencies = [
    h5py
    numpy
    pandas
    pyarrow
    requests
    scikit-learn
    tqdm
    xlrd
  ];
  # The wheel pins the latest patch releases (e.g. pandas>=3.0.6,
  # pyarrow>=25.0.1), slightly ahead of nixpkgs; the versions there work fine.
  dontCheckRuntimeDeps = true;
  pythonImportsCheck = ["aida_data.dense"];
  doCheck = false;
}
