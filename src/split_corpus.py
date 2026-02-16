from pathlib import Path
import pyarrow.parquet as pq

if __name__ == "__main__":
    VAL_SAMPLE_COUNT = 65_536
    TEST_SAMPLE_COUNT = 65_536
    pq_path = Path("/media/luksdrive2/LLMTrainingData/fineweb/10BT/000_00000.parquet")
    table = pq.read_table(pq_path)
    assert len(table) >= VAL_SAMPLE_COUNT + TEST_SAMPLE_COUNT

    val_table = table.slice(0, VAL_SAMPLE_COUNT)
    pq.write_table(val_table, "fineweb_000_00000_val.parquet")
    test_table = table.slice(VAL_SAMPLE_COUNT, TEST_SAMPLE_COUNT)
    pq.write_table(test_table, "fineweb_000_00000_test.parquet")
    if len(table) > VAL_SAMPLE_COUNT + TEST_SAMPLE_COUNT:
        train_table = table.slice(VAL_SAMPLE_COUNT + TEST_SAMPLE_COUNT)
        pq.write_table(train_table, "fineweb_000_00000_train.parquet")
