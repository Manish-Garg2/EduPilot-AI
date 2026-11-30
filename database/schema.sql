-- EduPilot AI SQLite Schema
-- Privacy-conscious relational storage for document metadata,
-- anonymised query telemetry, feedback, evaluation runs, and governance config.
-- Note: API keys and secrets are NEVER stored in this database.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    file_hash TEXT NOT NULL UNIQUE,
    file_type TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    upload_timestamp TEXT NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 1,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'processed',
    error_message TEXT,
    is_sample INTEGER NOT NULL DEFAULT 0,
    storage_path TEXT
);

CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash);
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);

CREATE TABLE IF NOT EXISTS query_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    query_text TEXT NOT NULL,
    query_category TEXT NOT NULL,
    topic TEXT NOT NULL DEFAULT 'General Academic',
    response_mode TEXT NOT NULL DEFAULT 'Detailed Learning',
    timestamp TEXT NOT NULL,
    response_time REAL NOT NULL DEFAULT 0.0,
    retrieval_count INTEGER NOT NULL DEFAULT 0,
    top_similarity REAL NOT NULL DEFAULT 0.0,
    supported_status TEXT NOT NULL DEFAULT 'supported',
    cited_documents TEXT NOT NULL DEFAULT '[]',
    is_synthetic INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_query_logs_timestamp ON query_logs(timestamp);
CREATE INDEX IF NOT EXISTS idx_query_logs_category ON query_logs(query_category);
CREATE INDEX IF NOT EXISTS idx_query_logs_supported ON query_logs(supported_status);
CREATE INDEX IF NOT EXISTS idx_query_logs_session ON query_logs(session_id);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id INTEGER NOT NULL,
    rating TEXT NOT NULL CHECK (rating IN ('helpful', 'unhelpful')),
    feedback_text TEXT,
    timestamp TEXT NOT NULL,
    is_synthetic INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (query_id) REFERENCES query_logs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_feedback_query_id ON feedback(query_id);
CREATE INDEX IF NOT EXISTS idx_feedback_rating ON feedback(rating);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    test_case_id TEXT NOT NULL,
    category TEXT NOT NULL,
    retrieval_result TEXT NOT NULL,
    retrieval_relevance_score REAL NOT NULL DEFAULT 0.0,
    context_coverage_score REAL NOT NULL DEFAULT 0.0,
    citation_result TEXT NOT NULL,
    unsupported_handling_result TEXT NOT NULL,
    groundedness_review TEXT NOT NULL DEFAULT 'Requires Human Review',
    response_time REAL NOT NULL DEFAULT 0.0,
    timestamp TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_eval_run_id ON evaluation_results(run_id);
CREATE INDEX IF NOT EXISTS idx_eval_case_id ON evaluation_results(test_case_id);

CREATE TABLE IF NOT EXISTS governance_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
