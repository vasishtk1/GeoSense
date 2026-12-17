import io
import zipfile

import pandas as pd
import pytest
from PIL import Image

tf = pytest.importorskip("tensorflow")

from data.records import feature_spec, write_split  # noqa: E402


def test_write_and_read_back(tmp_path):
    zpath = tmp_path / "00.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for i in range(5):
            buf = io.BytesIO()
            Image.new("RGB", (682, 512)).save(buf, format="JPEG")
            z.writestr(f"00/{i}.jpg", buf.getvalue())
    df = pd.DataFrame({
        "id": [str(i) for i in range(5)], "lat": [1.0] * 5, "lon": [2.0] * 5, "cell": [3] * 5,
        "country": ["NA"] * 5, "zip_path": [str(zpath)] * 5, "member": [f"00/{i}.jpg" for i in range(5)],
    })
    result = write_split(df, "train", tmp_path / "out", {}, workers=2, log=lambda m: None)
    assert result == {"written": 5, "failed": 0, "shards": 1}
    files = list((tmp_path / "out" / "tfrecords" / "train").glob("*.tfrecord"))
    rows = [tf.io.parse_single_example(r, feature_spec()) for r in tf.data.TFRecordDataset(files)]
    assert len(rows) == 5
    assert int(rows[0]["cell"]) == 3 and rows[0]["country"].numpy() == b"NA"
    assert tf.io.decode_jpeg(rows[0]["image"]).shape == (256, 341, 3)
