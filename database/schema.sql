-- ============================================================================
-- DocuMind AI - Multi-User Supabase PostgreSQL Schema, RLS & Private Storage
-- Run this script in your Supabase Dashboard -> SQL Editor.
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ----------------------------------------------------------------------------
-- 1. Tables
-- ----------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS public.documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL DEFAULT auth.uid() REFERENCES auth.users(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    original_name TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    file_size_bytes BIGINT NOT NULL,
    page_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    title TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    storage_path TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_documents_user_hash UNIQUE (user_id, file_hash)
);

CREATE INDEX IF NOT EXISTS idx_documents_user_created
    ON public.documents (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS public.document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL DEFAULT auth.uid() REFERENCES auth.users(id) ON DELETE CASCADE,
    document_id UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER NOT NULL,
    content TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chunks_user_doc_idx
    ON public.document_chunks (user_id, document_id, chunk_index);

CREATE TABLE IF NOT EXISTS public.chat_history (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL DEFAULT auth.uid() REFERENCES auth.users(id) ON DELETE CASCADE,
    document_id UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    message TEXT NOT NULL,
    source_pages JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chat_user_doc_session
    ON public.chat_history (user_id, document_id, session_id, created_at);

CREATE TABLE IF NOT EXISTS public.quiz_questions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL DEFAULT auth.uid() REFERENCES auth.users(id) ON DELETE CASCADE,
    quiz_id UUID NOT NULL,
    document_id UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    difficulty TEXT NOT NULL,
    question_text TEXT NOT NULL,
    options JSONB NOT NULL,
    correct_answer TEXT NOT NULL,
    explanation TEXT NOT NULL,
    source_page INTEGER,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_quiz_user_quiz_id
    ON public.quiz_questions (user_id, quiz_id);

CREATE TABLE IF NOT EXISTS public.assessment_results (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL DEFAULT auth.uid() REFERENCES auth.users(id) ON DELETE CASCADE,
    quiz_id UUID NOT NULL,
    document_id UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    total_questions INTEGER NOT NULL,
    correct_count INTEGER NOT NULL,
    score_percentage DOUBLE PRECISION NOT NULL,
    feedback TEXT NOT NULL,
    improvement_topics JSONB NOT NULL DEFAULT '[]'::jsonb,
    answers JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_results_user_created
    ON public.assessment_results (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS public.flashcard_sets (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL DEFAULT auth.uid() REFERENCES auth.users(id) ON DELETE CASCADE,
    document_id UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    difficulty TEXT NOT NULL CHECK (difficulty IN ('Easy', 'Medium', 'Hard')),
    card_count INTEGER NOT NULL CHECK (card_count > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_flashcard_sets_user_created
    ON public.flashcard_sets (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS public.flashcards (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL DEFAULT auth.uid() REFERENCES auth.users(id) ON DELETE CASCADE,
    set_id UUID NOT NULL REFERENCES public.flashcard_sets(id) ON DELETE CASCADE,
    document_id UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    card_index INTEGER NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    source_page INTEGER,
    status TEXT NOT NULL DEFAULT 'unreviewed' CHECK (status IN ('unreviewed', 'known', 'revision')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_flashcards_user_set_idx
    ON public.flashcards (user_id, set_id, card_index);

-- ----------------------------------------------------------------------------
-- 2. Enable Row Level Security (RLS) on every user-owned table
-- ----------------------------------------------------------------------------

ALTER TABLE public.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.document_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.chat_history ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.quiz_questions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.assessment_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.flashcard_sets ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.flashcards ENABLE ROW LEVEL SECURITY;

ALTER TABLE public.documents FORCE ROW LEVEL SECURITY;
ALTER TABLE public.document_chunks FORCE ROW LEVEL SECURITY;
ALTER TABLE public.chat_history FORCE ROW LEVEL SECURITY;
ALTER TABLE public.quiz_questions FORCE ROW LEVEL SECURITY;
ALTER TABLE public.assessment_results FORCE ROW LEVEL SECURITY;
ALTER TABLE public.flashcard_sets FORCE ROW LEVEL SECURITY;
ALTER TABLE public.flashcards FORCE ROW LEVEL SECURITY;

-- ----------------------------------------------------------------------------
-- 2b. Explicit Role Grants (Block anon, grant authenticated CRUD)
-- ----------------------------------------------------------------------------

REVOKE ALL ON public.documents FROM anon;
REVOKE ALL ON public.document_chunks FROM anon;
REVOKE ALL ON public.chat_history FROM anon;
REVOKE ALL ON public.quiz_questions FROM anon;
REVOKE ALL ON public.assessment_results FROM anon;
REVOKE ALL ON public.flashcard_sets FROM anon;
REVOKE ALL ON public.flashcards FROM anon;

GRANT USAGE ON SCHEMA public TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.documents TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.document_chunks TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.chat_history TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.quiz_questions TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.assessment_results TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.flashcard_sets TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.flashcards TO authenticated;

-- ----------------------------------------------------------------------------
-- 3. Table RLS Policies (Strict user ownership + parent document ownership)
-- ----------------------------------------------------------------------------

-- documents
DROP POLICY IF EXISTS documents_select_own ON public.documents;
CREATE POLICY documents_select_own ON public.documents
    FOR SELECT TO authenticated
    USING (auth.uid() = user_id);

DROP POLICY IF EXISTS documents_insert_own ON public.documents;
CREATE POLICY documents_insert_own ON public.documents
    FOR INSERT TO authenticated
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS documents_update_own ON public.documents;
CREATE POLICY documents_update_own ON public.documents
    FOR UPDATE TO authenticated
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS documents_delete_own ON public.documents;
CREATE POLICY documents_delete_own ON public.documents
    FOR DELETE TO authenticated
    USING (auth.uid() = user_id);

-- document_chunks
DROP POLICY IF EXISTS chunks_select_own ON public.document_chunks;
CREATE POLICY chunks_select_own ON public.document_chunks
    FOR SELECT TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS chunks_insert_own ON public.document_chunks;
CREATE POLICY chunks_insert_own ON public.document_chunks
    FOR INSERT TO authenticated
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS chunks_update_own ON public.document_chunks;
CREATE POLICY chunks_update_own ON public.document_chunks
    FOR UPDATE TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    )
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS chunks_delete_own ON public.document_chunks;
CREATE POLICY chunks_delete_own ON public.document_chunks
    FOR DELETE TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

-- chat_history
DROP POLICY IF EXISTS chat_select_own ON public.chat_history;
CREATE POLICY chat_select_own ON public.chat_history
    FOR SELECT TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS chat_insert_own ON public.chat_history;
CREATE POLICY chat_insert_own ON public.chat_history
    FOR INSERT TO authenticated
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS chat_update_own ON public.chat_history;
CREATE POLICY chat_update_own ON public.chat_history
    FOR UPDATE TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    )
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS chat_delete_own ON public.chat_history;
CREATE POLICY chat_delete_own ON public.chat_history
    FOR DELETE TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

-- quiz_questions
DROP POLICY IF EXISTS quiz_select_own ON public.quiz_questions;
CREATE POLICY quiz_select_own ON public.quiz_questions
    FOR SELECT TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS quiz_insert_own ON public.quiz_questions;
CREATE POLICY quiz_insert_own ON public.quiz_questions
    FOR INSERT TO authenticated
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS quiz_update_own ON public.quiz_questions;
CREATE POLICY quiz_update_own ON public.quiz_questions
    FOR UPDATE TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    )
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS quiz_delete_own ON public.quiz_questions;
CREATE POLICY quiz_delete_own ON public.quiz_questions
    FOR DELETE TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

-- assessment_results
DROP POLICY IF EXISTS results_select_own ON public.assessment_results;
CREATE POLICY results_select_own ON public.assessment_results
    FOR SELECT TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS results_insert_own ON public.assessment_results;
CREATE POLICY results_insert_own ON public.assessment_results
    FOR INSERT TO authenticated
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS results_update_own ON public.assessment_results;
CREATE POLICY results_update_own ON public.assessment_results
    FOR UPDATE TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    )
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS results_delete_own ON public.assessment_results;
CREATE POLICY results_delete_own ON public.assessment_results
    FOR DELETE TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

-- flashcard_sets
DROP POLICY IF EXISTS flashcard_sets_select_own ON public.flashcard_sets;
CREATE POLICY flashcard_sets_select_own ON public.flashcard_sets
    FOR SELECT TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS flashcard_sets_insert_own ON public.flashcard_sets;
CREATE POLICY flashcard_sets_insert_own ON public.flashcard_sets
    FOR INSERT TO authenticated
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS flashcard_sets_update_own ON public.flashcard_sets;
CREATE POLICY flashcard_sets_update_own ON public.flashcard_sets
    FOR UPDATE TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    )
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS flashcard_sets_delete_own ON public.flashcard_sets;
CREATE POLICY flashcard_sets_delete_own ON public.flashcard_sets
    FOR DELETE TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

-- flashcards
DROP POLICY IF EXISTS flashcards_select_own ON public.flashcards;
CREATE POLICY flashcards_select_own ON public.flashcards
    FOR SELECT TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.flashcard_sets s
            WHERE s.id = set_id AND s.user_id = auth.uid()
        )
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS flashcards_insert_own ON public.flashcards;
CREATE POLICY flashcards_insert_own ON public.flashcards
    FOR INSERT TO authenticated
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.flashcard_sets s
            WHERE s.id = set_id AND s.user_id = auth.uid()
        )
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS flashcards_update_own ON public.flashcards;
CREATE POLICY flashcards_update_own ON public.flashcards
    FOR UPDATE TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.flashcard_sets s
            WHERE s.id = set_id AND s.user_id = auth.uid()
        )
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    )
    WITH CHECK (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.flashcard_sets s
            WHERE s.id = set_id AND s.user_id = auth.uid()
        )
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

DROP POLICY IF EXISTS flashcards_delete_own ON public.flashcards;
CREATE POLICY flashcards_delete_own ON public.flashcards
    FOR DELETE TO authenticated
    USING (
        auth.uid() = user_id
        AND EXISTS (
            SELECT 1 FROM public.flashcard_sets s
            WHERE s.id = set_id AND s.user_id = auth.uid()
        )
        AND EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND d.user_id = auth.uid()
        )
    );

-- ----------------------------------------------------------------------------
-- 4. Private Storage Bucket & Storage RLS Policies
-- ----------------------------------------------------------------------------

INSERT INTO storage.buckets (id, name, public)
VALUES ('documents-private', 'documents-private', false)
ON CONFLICT (id) DO UPDATE SET public = false;

DROP POLICY IF EXISTS storage_select_own_pdfs ON storage.objects;
CREATE POLICY storage_select_own_pdfs ON storage.objects
    FOR SELECT TO authenticated
    USING (
        bucket_id = 'documents-private'
        AND (storage.foldername(name))[1] = auth.uid()::text
    );

DROP POLICY IF EXISTS storage_insert_own_pdfs ON storage.objects;
CREATE POLICY storage_insert_own_pdfs ON storage.objects
    FOR INSERT TO authenticated
    WITH CHECK (
        bucket_id = 'documents-private'
        AND (storage.foldername(name))[1] = auth.uid()::text
    );

DROP POLICY IF EXISTS storage_update_own_pdfs ON storage.objects;
CREATE POLICY storage_update_own_pdfs ON storage.objects
    FOR UPDATE TO authenticated
    USING (
        bucket_id = 'documents-private'
        AND (storage.foldername(name))[1] = auth.uid()::text
    )
    WITH CHECK (
        bucket_id = 'documents-private'
        AND (storage.foldername(name))[1] = auth.uid()::text
    );

DROP POLICY IF EXISTS storage_delete_own_pdfs ON storage.objects;
CREATE POLICY storage_delete_own_pdfs ON storage.objects
    FOR DELETE TO authenticated
    USING (
        bucket_id = 'documents-private'
        AND (storage.foldername(name))[1] = auth.uid()::text
    );
