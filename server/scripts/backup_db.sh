#!/usr/bin/env bash
set -euo pipefail

# Consistent online backup of the Mohalla SQLite (WAL) database.
# Usage:
#   ./scripts/backup_db.sh [db_path] [backup_dir]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DB_PATH="${1:-${SERVER_DIR}/data/mohalla.db}"
BACKUP_DIR="${2:-${SERVER_DIR}/data/backups}"

if [[ ! -f "${DB_PATH}" ]]; then
  echo "ERROR: Database not found at ${DB_PATH}" >&2
  exit 1
fi

mkdir -p "${BACKUP_DIR}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_FILE="${BACKUP_DIR}/mohalla-${TS}.db"

sqlite3 "${DB_PATH}" "PRAGMA wal_checkpoint(TRUNCATE);"
sqlite3 "${DB_PATH}" ".backup '${OUT_FILE}'"

CHECK="$(sqlite3 "${OUT_FILE}" "PRAGMA integrity_check;")"
if [[ "${CHECK}" != "ok" ]]; then
  echo "ERROR: Backup integrity check failed: ${CHECK}" >&2
  rm -f "${OUT_FILE}"
  exit 1
fi

echo "Backup created and verified: ${OUT_FILE}"
