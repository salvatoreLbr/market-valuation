"""add listId to Watchlist

Revision ID: a41c7e2d9b10
Revises: e75c8f4c83f1
Create Date: 2026-12-30 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import context, op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a41c7e2d9b10'
down_revision: Union[str, None] = 'e75c8f4c83f1'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # The pages already used listId while the model did not declare it: some
    # databases have the column, others don't
    if context.is_offline_mode():
        op.execute(
            'ALTER TABLE "Watchlist" ADD COLUMN IF NOT EXISTS "listId" INTEGER '
            'REFERENCES "Lists" (id)'
        )
        return
    column_list = sa.inspect(op.get_bind()).get_columns('Watchlist')
    if 'listId' not in {column['name'] for column in column_list}:
        op.add_column(
            'Watchlist',
            sa.Column('listId', sa.Integer(), sa.ForeignKey('Lists.id'), nullable=True),
        )


def downgrade() -> None:
    # The column may predate this migration: dropping it could lose the
    # favourites of the users, and the previous code ignores it
    pass
