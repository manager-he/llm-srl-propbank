from tools import DataManager
import pytest
from config import FRAMEDIR, DATADIR, raw_data_name

@pytest.fixture
def dataM():
    return DataManager()

@pytest.mark.parametrize("path", raw_data_name.values())
def test_build_dataset(dataM, path):
    dataM.build_dataset(DATADIR + "/" + path)


@pytest.mark.parametrize("path", raw_data_name.values())
def test_fetch_frame_dataset(dataM, path):
    dataset = dataM.build_dataset(DATADIR + "/" + path)
    for data in dataset:
        for srl in data["srl"]:
            dataM.get_roleset_text(srl["sense"])


@pytest.mark.parametrize("path", raw_data_name.values())
def test_aggregate_dataset(dataM, path):
    dataset = dataM.build_dataset(DATADIR + "/" + path)
    dataM.aggregate_dataset(dataset, path)