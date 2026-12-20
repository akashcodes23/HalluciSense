"""Initial Schema Migration for HalluciSense.

Creates the baseline production ORM schema (users, chats, messages,
verification_reports, sentence_analyses, evidence_items, analytics_events)
plus organizations. Leaves post-001 schema evolutions (corrected_response in
002_add_corrected_response, nullable P2/P3 scores in 003_make_scores_nullable)
to their dedicated revisions so `alembic upgrade head` works cleanly on both
completely empty and existing pre-002 databases.

Revision ID: 001_initial_schema
Revises:
Create Date: 2026-08-03
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    existing_tables = set(sa.inspect(bind).get_table_names())

    if "organizations" not in existing_tables:
        op.create_table(
            "organizations",
            sa.Column("id", sa.String(length=36), primary_key=True),
            sa.Column("name", sa.String(length=255), nullable=False),
            sa.Column("slug", sa.String(length=100), unique=True, nullable=False),
            sa.Column("plan_tier", sa.String(length=50), default="ENTERPRISE"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )

    if "users" not in existing_tables:
        op.create_table(
            "users",
            sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
            sa.Column("email", sa.String(length=320), nullable=False),
            sa.Column("hashed_password", sa.Text(), nullable=True),
            sa.Column("full_name", sa.String(length=255), nullable=False, server_default=""),
            sa.Column("avatar_url", sa.Text(), nullable=True),
            sa.Column("role", sa.String(length=20), nullable=False, server_default="USER"),
            sa.Column("preferred_model", sa.String(length=100), nullable=False, server_default="gemini-2.0-flash"),
            sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
            sa.Column("is_verified", sa.Boolean(), nullable=False, server_default=sa.text("false")),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.UniqueConstraint("email", name="uq_users_email"),
        )
        op.create_index("ix_users_id", "users", ["id"], unique=False)
        op.create_index("ix_users_email", "users", ["email"], unique=True)
        op.create_index("ix_users_role", "users", ["role"], unique=False)

    if "chats" not in existing_tables:
        op.create_table(
            "chats",
            sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
            sa.Column("user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("title", sa.String(length=512), nullable=False, server_default="New Chat"),
            sa.Column("model_used", sa.String(length=100), nullable=False, server_default="gemini-2.0-flash"),
            sa.Column("is_archived", sa.Boolean(), nullable=False, server_default=sa.text("false")),
            sa.Column("last_message_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("metadata", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_chats_id", "chats", ["id"], unique=False)
        op.create_index("ix_chats_user_id", "chats", ["user_id"], unique=False)

    if "messages" not in existing_tables:
        op.create_table(
            "messages",
            sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
            sa.Column("chat_id", sa.Uuid(), sa.ForeignKey("chats.id", ondelete="CASCADE"), nullable=False),
            sa.Column("user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
            sa.Column("role", sa.String(length=20), nullable=False, server_default="USER"),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column("raw_logits", sa.JSON(), nullable=True),
            sa.Column("processing_time_ms", sa.Float(), nullable=True),
            sa.Column("verification_status", sa.String(length=20), nullable=False, server_default="PENDING"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_messages_id", "messages", ["id"], unique=False)
        op.create_index("ix_messages_chat_id", "messages", ["chat_id"], unique=False)
        op.create_index("ix_messages_user_id", "messages", ["user_id"], unique=False)
        op.create_index("ix_messages_verification_status", "messages", ["verification_status"], unique=False)

    if "verification_reports" not in existing_tables:
        op.create_table(
            "verification_reports",
            sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
            sa.Column("message_id", sa.Uuid(), sa.ForeignKey("messages.id", ondelete="CASCADE"), nullable=False),
            sa.Column("overall_h_score", sa.Float(), nullable=False),
            sa.Column("overall_risk_level", sa.String(length=30), nullable=False, server_default="NEEDS_VERIFICATION"),
            sa.Column("factual_error_score", sa.Float(), nullable=False, server_default="0.0"),
            sa.Column("confidence_gap_score", sa.Float(), nullable=False, server_default="0.0"),
            sa.Column("consistency_failure_score", sa.Float(), nullable=False, server_default="0.0"),
            sa.Column("weights_used", sa.JSON(), nullable=False),
            sa.Column("pillar1_summary", sa.JSON(), nullable=True),
            sa.Column("pillar2_summary", sa.JSON(), nullable=True),
            sa.Column("pillar3_summary", sa.JSON(), nullable=True),
            sa.Column("processing_time_ms", sa.Float(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.UniqueConstraint("message_id", name="uq_verification_reports_message_id"),
        )
        op.create_index("ix_verification_reports_id", "verification_reports", ["id"], unique=False)
        op.create_index("ix_verification_reports_message_id", "verification_reports", ["message_id"], unique=True)
        op.create_index("ix_verification_reports_overall_risk_level", "verification_reports", ["overall_risk_level"], unique=False)

    if "sentence_analyses" not in existing_tables:
        op.create_table(
            "sentence_analyses",
            sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
            sa.Column("report_id", sa.Uuid(), sa.ForeignKey("verification_reports.id", ondelete="CASCADE"), nullable=False),
            sa.Column("sentence_index", sa.Integer(), nullable=False),
            sa.Column("sentence_text", sa.Text(), nullable=False),
            sa.Column("start_char", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("end_char", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("h_score", sa.Float(), nullable=False),
            sa.Column("risk_level", sa.String(length=30), nullable=False, server_default="NEEDS_VERIFICATION"),
            sa.Column("color_code", sa.String(length=10), nullable=False, server_default="#F59E0B"),
            sa.Column("factual_error", sa.Float(), nullable=False, server_default="0.0"),
            sa.Column("confidence_gap", sa.Float(), nullable=False, server_default="0.0"),
            sa.Column("consistency_failure", sa.Float(), nullable=False, server_default="0.0"),
            sa.Column("reasoning", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_sentence_analyses_id", "sentence_analyses", ["id"], unique=False)
        op.create_index("ix_sentence_analyses_report_id", "sentence_analyses", ["report_id"], unique=False)

    if "evidence_items" not in existing_tables:
        op.create_table(
            "evidence_items",
            sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
            sa.Column("sentence_analysis_id", sa.Uuid(), sa.ForeignKey("sentence_analyses.id", ondelete="CASCADE"), nullable=False),
            sa.Column("claim", sa.Text(), nullable=False),
            sa.Column("snippet", sa.Text(), nullable=False),
            sa.Column("source_name", sa.String(length=512), nullable=False),
            sa.Column("source_url", sa.Text(), nullable=True),
            sa.Column("similarity_score", sa.Float(), nullable=False, server_default="0.0"),
            sa.Column("is_supporting", sa.Boolean(), nullable=False, server_default=sa.text("true")),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_evidence_items_id", "evidence_items", ["id"], unique=False)
        op.create_index("ix_evidence_items_sentence_analysis_id", "evidence_items", ["sentence_analysis_id"], unique=False)

    if "analytics_events" not in existing_tables:
        op.create_table(
            "analytics_events",
            sa.Column("id", sa.Uuid(), primary_key=True, nullable=False),
            sa.Column("user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
            sa.Column("event_type", sa.String(length=100), nullable=False),
            sa.Column("payload", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_analytics_events_id", "analytics_events", ["id"], unique=False)
        op.create_index("ix_analytics_events_user_id", "analytics_events", ["user_id"], unique=False)
        op.create_index("ix_analytics_events_event_type", "analytics_events", ["event_type"], unique=False)


def downgrade() -> None:
    bind = op.get_bind()
    existing_tables = set(sa.inspect(bind).get_table_names())
    for tbl in (
        "analytics_events",
        "evidence_items",
        "sentence_analyses",
        "verification_reports",
        "messages",
        "chats",
        "users",
        "organizations",
    ):
        if tbl in existing_tables:
            op.drop_table(tbl)
