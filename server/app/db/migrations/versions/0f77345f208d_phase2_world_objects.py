"""phase2_world_objects

Revision ID: 0f77345f208d
Revises: 8df75b619b2b
Create Date: 2026-12-26 19:21:24.712351
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = '0f77345f208d'
down_revision = '8df75b619b2b'
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if 'world_objects' not in inspector.get_table_names():
        op.create_table(
            'world_objects',
            sa.Column('id', sa.String(), nullable=False),
            sa.Column('name', sa.String(), nullable=False),
            sa.Column('type', sa.String(), nullable=True),
            sa.Column('place_id', sa.String(), nullable=True),
            sa.Column('tile_x', sa.Integer(), nullable=True),
            sa.Column('tile_y', sa.Integer(), nullable=True),
            sa.Column('state_json', sa.Text(), server_default='{}', nullable=False),
            sa.Column('owner_npc_id', sa.String(), nullable=True),
            sa.Column('reserved_by', sa.String(), nullable=True),
            sa.Column('reserved_until_sim_min', sa.Integer(), nullable=True),
            sa.Column('affordances_json', sa.Text(), server_default='[]', nullable=False),
            sa.ForeignKeyConstraint(['place_id'], ['places.id']),
            sa.PrimaryKeyConstraint('id'),
        )
        op.create_index('idx_objects_place', 'world_objects', ['place_id'], unique=False)


def downgrade() -> None:
    op.drop_index('idx_objects_place', table_name='world_objects')
    op.drop_table('world_objects')
