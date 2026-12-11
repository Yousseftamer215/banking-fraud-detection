from scripts.generate_data import generate
from src.data_pipeline import load_and_prepare

def test_pipeline_shapes(tmp_path):
    path=tmp_path/"transactions.csv"
    generate(rows=500,output=str(path))
    df,Xtr,Xte,ytr,yte,prep=load_and_prepare(str(path))
    assert len(Xtr)+len(Xte)==len(df)
    assert set(ytr.unique()).issubset({0,1})
    prep.fit(Xtr,ytr)
    assert prep.transform(Xte).shape[0]==len(Xte)
