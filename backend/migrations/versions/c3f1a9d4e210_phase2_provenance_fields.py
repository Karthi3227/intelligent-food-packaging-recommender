"""phase 2 provenance fields (additive)

Adds, without touching existing data:
* source_locator + verification_status (default 'extracted') on every evidence table
* shelf_life_experiment: experiment_key (unique), shelf_life_derivation, derivation_note
* suitability_label: evidence_quote, 'specification_derived' label basis,
  published_statement labels must carry a quote
* packaging_structure.is_multilayer becomes nullable (NULL = not reported by the source)

Hand-written. batch_alter_table makes the same file work on SQLite (table rebuild) and
PostgreSQL (plain ALTER).

Revision ID: c3f1a9d4e210
Revises: ab6752c2e756
Create Date: 2026-12-10
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "c3f1a9d4e210"
down_revision: Union[str, Sequence[str], None] = "ab6752c2e756"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

EVIDENCE_TABLES = (
    "food_property", "barrier_property", "mechanical_property", "cost_record",
    "sustainability_record", "shelf_life_experiment", "suitability_label",
)
OLD_BASES = "label_basis IN ('experimental', 'published_statement', 'expert_review')"
NEW_BASES = ("label_basis IN ('experimental', 'published_statement', 'expert_review', "
             "'specification_derived')")


def upgrade() -> None:
    with op.batch_alter_table("packaging_structure") as batch:
        batch.alter_column("is_multilayer", existing_type=sa.Boolean(), nullable=True,
                           server_default=None)

    for table in EVIDENCE_TABLES:
        with op.batch_alter_table(table) as batch:
            batch.add_column(sa.Column("source_locator", sa.String(200), nullable=True))
            batch.add_column(sa.Column("verification_status", sa.String(20),
                                       server_default="extracted", nullable=False))
            batch.create_check_constraint(
                op.f(f"ck_{table}_verification_status_valid"),
                "verification_status IN ('extracted', 'verified', 'rejected')",
            )

    with op.batch_alter_table("shelf_life_experiment") as batch:
        batch.add_column(sa.Column("experiment_key", sa.String(120), nullable=True))
        batch.add_column(sa.Column("shelf_life_derivation", sa.String(20),
                                   server_default="reported", nullable=False))
        batch.add_column(sa.Column("derivation_note", sa.Text(), nullable=True))
        batch.create_unique_constraint(
            op.f("uq_shelf_life_experiment_experiment_key"), ["experiment_key"])
        batch.create_check_constraint(
            op.f("ck_shelf_life_experiment_derivation_valid"),
            "shelf_life_derivation IN ('reported', 'derived_threshold')")
        batch.create_check_constraint(
            op.f("ck_shelf_life_experiment_derived_needs_note"),
            "shelf_life_derivation <> 'derived_threshold' OR derivation_note IS NOT NULL")

    with op.batch_alter_table("suitability_label") as batch:
        batch.add_column(sa.Column("evidence_quote", sa.Text(), nullable=True))
        batch.drop_constraint(op.f("ck_suitability_label_label_basis_valid"), type_="check")
        batch.create_check_constraint(op.f("ck_suitability_label_label_basis_valid"), NEW_BASES)
        batch.create_check_constraint(
            op.f("ck_suitability_label_published_needs_quote"),
            "label_basis <> 'published_statement' OR evidence_quote IS NOT NULL")


def downgrade() -> None:
    with op.batch_alter_table("suitability_label") as batch:
        batch.drop_constraint(op.f("ck_suitability_label_published_needs_quote"), type_="check")
        batch.drop_constraint(op.f("ck_suitability_label_label_basis_valid"), type_="check")
        batch.create_check_constraint(op.f("ck_suitability_label_label_basis_valid"), OLD_BASES)
        batch.drop_column("evidence_quote")

    with op.batch_alter_table("shelf_life_experiment") as batch:
        batch.drop_constraint(op.f("ck_shelf_life_experiment_derived_needs_note"), type_="check")
        batch.drop_constraint(op.f("ck_shelf_life_experiment_derivation_valid"), type_="check")
        batch.drop_constraint(op.f("uq_shelf_life_experiment_experiment_key"), type_="unique")
        batch.drop_column("derivation_note")
        batch.drop_column("shelf_life_derivation")
        batch.drop_column("experiment_key")

    op.execute("UPDATE packaging_structure SET is_multilayer = false WHERE is_multilayer IS NULL")
    with op.batch_alter_table("packaging_structure") as batch:
        batch.alter_column("is_multilayer", existing_type=sa.Boolean(), nullable=False,
                           server_default=sa.false())

    for table in EVIDENCE_TABLES:
        with op.batch_alter_table(table) as batch:
            batch.drop_constraint(op.f(f"ck_{table}_verification_status_valid"), type_="check")
            batch.drop_column("verification_status")
            batch.drop_column("source_locator")
