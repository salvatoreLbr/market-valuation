"""add out-of-sample columns to the strategies

Revision ID: c5d8f0a3e621
Revises: a41c7e2d9b10
Create Date: 2026-12-30 16:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c5d8f0a3e621'
down_revision: Union[str, None] = 'a41c7e2d9b10'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# table -> suffixes of its strategies
STRATEGY_DICT = {
    'StocksSimulationRSIMFI': ['RSI', 'MFI'],
    'StocksSimulationRetDistribution': ['RET'],
    'StocksSimulationElliottWaves': ['EW'],
}


def upgrade() -> None:
    for table, suffix_list in STRATEGY_DICT.items():
        op.add_column(table, sa.Column('oosStartDate', sa.Date(), nullable=True))
        op.add_column(table, sa.Column('retBuyHoldOOS', sa.Float(), nullable=True))
        for suffix in suffix_list:
            op.add_column(table, sa.Column(f'retStrategyOOS{suffix}', sa.Float(), nullable=True))
            op.add_column(table, sa.Column(f'nTradeOOS{suffix}', sa.Integer(), nullable=True))


def downgrade() -> None:
    for table, suffix_list in STRATEGY_DICT.items():
        for suffix in suffix_list:
            op.drop_column(table, f'nTradeOOS{suffix}')
            op.drop_column(table, f'retStrategyOOS{suffix}')
        op.drop_column(table, 'retBuyHoldOOS')
        op.drop_column(table, 'oosStartDate')
