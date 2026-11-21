import pandas as pd
import sqlite3

df = pd.read_csv(
    "./datasets/Swissprot_Membrane_Types_Train_Validation_dataset.csv", index_col=0
)
print(df)
print(df["ACC"].nunique())

swissprot_accessions = df["ACC"].tolist()


# db_file = "/cta/share/users/uniprot/uniref/uniref50_2026_02/uniref50_representatives.db"
# con = sqlite3.connect(db_file)
# print(con.execute("SELECT name, sql FROM sqlite_master WHERE type='table'").fetchall())
# con.close()

# print(accessions.head())
# accessions.to_csv("./datasets/uniref50_accessions.csv")


def in_uniref50(accessions: list[str], db: str) -> list[bool]:
    """Check if proteins are in uniref50 database."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    print(
        con.execute("SELECT name, sql FROM sqlite_master WHERE type='table'").fetchall()
    )
    acc_string = ",".join(f"'{acc}'" for acc in accessions)

    query = f"SELECT uniprot_accession FROM uniref50_members WHERE uniprot_accession IN ({acc_string})"
    found: set[str] = {row[0] for row in con.execute(query)}
    con.close()
    print(f"Query finished for: {db}")
    return [acc in found for acc in accessions]


db_file = "/cta/share/users/uniprot/uniref/uniref50_2026_02/uniref50_members.db"
exists_in_uniref50_202602 = in_uniref50(swissprot_accessions, db_file)
# db_file = "/cta/share/users/uniprot/uniref/uniref50_2026_01/uniref50_members.db"
# exists_in_uniref50_202601 = in_uniref50(swissprot_accessions, db_file)
db_file = "/cta/share/users/uniprot/uniref/uniref_2025_01/uniref50_representatives.db"
exists_in_uniref50_202501 = in_uniref50(swissprot_accessions, db_file)
db_file = "/cta/share/users/uniprot/uniref/uniref_2024_06/uniref50_representatives.db"
exists_in_uniref50_202406 = in_uniref50(swissprot_accessions, db_file)

df["IN_UNIREF50_202602"] = exists_in_uniref50_202602
# df["IN_UNIREF50_202601"] = exists_in_uniref50_202601
df["IN_UNIREF50_202501"] = exists_in_uniref50_202501
df["IN_UNIREF50_202406"] = exists_in_uniref50_202406

df.to_csv(
    "./datasets/Swissprot_Membrane_Types_Train_Validation_dataset_uniref_checked.csv",
    index=False,
)


# uniref50_data = pd.read_xml("/cta/share/users/uniprot/uniref/uniref50_2026_02/uniref50.xml")
# print(uniref50_data)
