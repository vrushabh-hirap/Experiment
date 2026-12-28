"""phase3_schedules

Revision ID: a1b2c3d4e5f6
Revises: 0f77345f208d
Create Date: 2026-12-26 20:30:00.000000
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = 'a1b2c3d4e5f6'
down_revision = '0f77345f208d'
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if 'schedules' not in inspector.get_table_names():
        op.create_table(
            'schedules',
            sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
            sa.Column('npc_id', sa.String(), nullable=False),
            sa.Column('day_type', sa.String(), server_default='all', nullable=False),
            sa.Column('start_min', sa.Integer(), nullable=False),
            sa.Column('end_min', sa.Integer(), nullable=False),
            sa.Column('activity', sa.String(), nullable=False),
            sa.Column('place_id', sa.String(), nullable=True),
            sa.Column('priority', sa.Integer(), server_default='5', nullable=False),
            sa.ForeignKeyConstraint(['npc_id'], ['npcs.id'], ondelete='CASCADE'),
            sa.ForeignKeyConstraint(['place_id'], ['places.id']),
            sa.PrimaryKeyConstraint('id'),
        )


def downgrade() -> None:
    op.drop_table('schedules')
