"""Load the three CSV files and fail loudly if anything is wrong with them."""

import csv
from datetime import date
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.config import DATA_DIR
from src.parsers import normalise_postcode


class DataError(Exception):
    """A data file is missing, has missing columns, or has a bad row."""


class Record(BaseModel):
    """Base for one CSV row: trims spaces, cannot be changed after loading."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)


class Property(Record):
    property_id: str = Field(min_length=1)
    property_name: str = Field(min_length=1)
    address: str
    town: str
    postcode: str = Field(min_length=5)
    listing_category: Literal["new_build", "resale"]
    property_type: str
    bedrooms: int = Field(ge=0)
    bathrooms: int = Field(ge=0)
    price_gbp: int = Field(gt=0)
    status: Literal["available", "under_offer", "sold"]
    description: str
    branch: str
    listed_date: date

    @field_validator("postcode")
    @classmethod
    def _tidy_postcode(cls, value: str) -> str:
        return normalise_postcode(value)


class SellerPostcode(Record):
    postcode: str = Field(min_length=5)

    @field_validator("postcode")
    @classmethod
    def _tidy_postcode(cls, value: str) -> str:
        return normalise_postcode(value)


class Faq(Record):
    faq_id: str = Field(min_length=1)
    category: str
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


RecordT = TypeVar("RecordT", bound=Record)


def _load(path: Path, model: type[RecordT]) -> list[RecordT]:
    if not path.is_file():
        raise DataError(f"Data file not found: {path}")

    # utf-8-sig also handles the hidden marker Excel adds at the start of a CSV
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = set(model.model_fields) - set(reader.fieldnames or [])
        if missing:
            raise DataError(f"{path.name}: missing columns {sorted(missing)}")

        records = []
        for line_number, row in enumerate(reader, start=2):  # line 1 is the header
            try:
                records.append(model.model_validate(row))
            except ValidationError as error:
                raise DataError(f"{path.name} line {line_number}: {error}") from error

    if not records:
        raise DataError(f"{path.name} has no rows")
    return records


def load_properties(data_dir: Path = DATA_DIR) -> list[Property]:
    properties = _load(data_dir / "properties_for_buyers.csv", Property)
    if len({p.property_id for p in properties}) != len(properties):
        raise DataError("properties_for_buyers.csv: duplicate property_id")
    return properties


def load_seller_postcodes(data_dir: Path = DATA_DIR) -> frozenset[str]:
    """A set, because the only question is 'is this postcode covered?'."""
    rows = _load(data_dir / "seller_coverage.csv", SellerPostcode)
    return frozenset(row.postcode for row in rows)


def load_faqs(data_dir: Path = DATA_DIR) -> list[Faq]:
    return _load(data_dir / "faq.csv", Faq)
