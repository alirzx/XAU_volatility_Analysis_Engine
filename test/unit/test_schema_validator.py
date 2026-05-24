# import pandas as pd

# from src.data.validation.schema_validator import SchemaValidator


# def test_schema_validator_passes():
#     df = pd.DataFrame(
#         {
#             "timestamp": ["2025-01-01"],
#             "open": [1],
#             "high": [1],
#             "low": [1],
#             "close": [1],
#             "volume": [1],
#         }
#     )

#     SchemaValidator.validate_columns(df)

import pandas as pd
from src.data.validation.schema_validator import SchemaValidator


def test_schema_validator_passes():
    df = pd.DataFrame(
        {
            "open": [1],
            "high": [1],
            "low": [1],
            "close": [1],
            "volume": [1],
        }
    )

    SchemaValidator.validate_columns(df)