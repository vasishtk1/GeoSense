import zipfile

from data.download import load_split


def test_load_split_handles_namibia_and_missing_sequence(tmp_path):
    csv = tmp_path / "meta.csv"
    csv.write_text(
        "id,latitude,longitude,country,sequence,region,city,extra\n"
        "111,-22.5,17.1,NA,seqA,Khomas,Windhoek,x\n"
        "222,48.8,2.3,FR,,IDF,Paris,y\n"
        "333,40.7,-74.0,US,seqB,NY,New York,z\n"
    )
    zpath = tmp_path / "00.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("00/111.jpg", b"x")
        z.writestr("00/222.jpg", b"x")
    df = load_split(csv, [zpath]).set_index("id")
    assert set(df.index) == {"111", "222"}  # 333 has no image in the zip
    assert df.loc["111", "country"] == "NA"
    assert df.loc["222", "sequence"] == "solo_222"
    assert df.loc["111", "member"] == "00/111.jpg"
