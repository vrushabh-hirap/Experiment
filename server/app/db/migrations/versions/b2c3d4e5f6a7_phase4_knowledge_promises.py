"""phase4_knowledge_promises

Revision ID: b2c3d4e5f6a7
Revises: a1b2c3d4e5f6
Create Date: 2026-12-28 10:00:00.000000
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = 'b2c3d4e5f6a7'
down_revision = 'a1b2c3d4e5f6'
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = set(inspector.get_table_names())
    if 'knowledge' not in tables:
        op.create_table(
            'knowledge',
            sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
            sa.Column('npc_id', sa.String(), nullable=False),
            sa.Column('fact_key', sa.String(), nullable=False),
            sa.Column('description', sa.Text(), nullable=False),
            sa.Column('category', sa.String(), server_default='general', nullable=False),
            sa.Column('confidence', sa.Float(), server_default='0.9', nullable=False),
            sa.Column('hops', sa.Integer(), server_default='0', nullable=False),
            sa.Column('source_type', sa.String(), server_default='observation', nullable=False),
            sa.Column('source_npc_id', sa.String(), nullable=True),
            sa.Column('learned_sim_min', sa.Integer(), nullable=True),
            sa.Column('learned_time_text', sa.String(), nullable=True),
            sa.Column('last_updated_sim_min', sa.Integer(), nullable=True),
            sa.Column('active', sa.Integer(), server_default='1', nullable=False),
            sa.Column('event_id', sa.Integer(), nullable=True),
            sa.ForeignKeyConstraint(['npc_id'], ['npcs.id'], ondelete='CASCADE'),
            sa.PrimaryKeyConstraint('id'),
            sa.UniqueConstraint('npc_id', 'fact_key', name='uq_knowledge_npc_fact'),
        )
        op.create_index('idx_knowledge_npc_conf', 'knowledge', ['npc_id', 'confidence'])
    if 'promises' not in tables:
        op.create_table(
            'promises',
            sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
            sa.Column('from_npc_id', sa.String(), nullable=False),
            sa.Column('to_npc_id', sa.String(), nullable=True),
            sa.Column('task_key', sa.String(), nullable=False),
            sa.Column('description', sa.Text(), nullable=False),
            sa.Column('object_id', sa.String(), nullable=True),
            sa.Column('due_sim_min', sa.Integer(), nullable=False),
            sa.Column('created_sim_min', sa.Integer(), nullable=False),
            sa.Column('status', sa.String(), server_default='open', nullable=False),
            sa.Column('resolved_sim_min', sa.Integer(), nullable=True),
            sa.Column('evidence_event_id', sa.Integer(), nullable=True),
            sa.Column('source_conversation_id', sa.Integer(), nullable=True),
            sa.ForeignKeyConstraint(['from_npc_id'], ['npcs.id'], ondelete='CASCADE'),
            sa.ForeignKeyConstraint(['to_npc_id'], ['npcs.id'], ondelete='SET NULL'),
            sa.PrimaryKeyConstraint('id'),
        )
        op.create_index('idx_promises_status_due', 'promises', ['status', 'due_sim_min'])
        op.create_index('idx_promises_from', 'promises', ['from_npc_id'])
        op.create_index('idx_promises_to', 'promises', ['to_npc_id'])


def downgrade() -> None:
    op.drop_table('promises')
    op.drop_table('knowledge')
