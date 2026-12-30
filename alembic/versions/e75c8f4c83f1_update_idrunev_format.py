"""update idRunEv format

Revision ID: e75c8f4c83f1
Revises: 93bcd95a141e
Create Date: 2026-05-08 11:45:11.279617

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'e75c8f4c83f1'
down_revision: Union[str, None] = '93bcd95a141e'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Cambia la colonna da Integer a String (VARCHAR)
    op.alter_column('DataSimulationEV', 'idRunEv',
               existing_type=sa.Integer(),
               type_=sa.String(length=100),
               postgresql_using='"idRunEv"::varchar'
    ) # Necessario solo se usi PostgreSQL
    op.alter_column('StocksSimulationEV', 'idRunEv',
               existing_type=sa.Integer(),
               type_=sa.String(length=100),
               postgresql_using='"idRunEv"::varchar'
    )
    op.alter_column('StocksAnalytics', 'idRunEv',
               existing_type=sa.Integer(),
               type_=sa.String(length=100),
               postgresql_using='"idRunEv"::varchar'
    )


def downgrade() -> None:
    # Torna da String a Integer (attenzione ai dati non numerici!)
    op.alter_column('DataSimulationEV', 'idRunEv',
               existing_type=sa.String(length=100),
               type_=sa.Integer(),
               postgresql_using='"idRunEv"::integer')
    # Torna da String a Integer (attenzione ai dati non numerici!)
    op.alter_column('StocksSimulationEV', 'idRunEv',
               existing_type=sa.String(length=100),
               type_=sa.Integer(),
                postgresql_using='"idRunEv"::integer'
    )
    # Torna da String a Integer (attenzione ai dati non numerici!)
    op.alter_column('StocksAnalytics', 'idRunEv',
               existing_type=sa.String(length=100),
               type_=sa.Integer(),
               postgresql_using='"idRunEv"::integer')
