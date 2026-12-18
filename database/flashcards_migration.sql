-- ============================================================================
-- DocuMind AI - AI Flashcards Migration (Tables, Indexes & Strict RLS Policies)
-- Safe to run on an existing DocuMind AI Supabase database without modifying
-- existing tables or policies. Run in Supabase Dashboard -> SQL Editor.
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ----------------------------------------------------------------------------
-- 1. Flashcards Tables
-- ----------------------------------------------------------------------------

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
-- 2. Enable & Force Row Level Security + Role Grants
-- ----------------------------------------------------------------------------

ALTER TABLE public.flashcard_sets ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.flashcards ENABLE ROW LEVEL SECURITY;

ALTER TABLE public.flashcard_sets FORCE ROW LEVEL SECURITY;
ALTER TABLE public.flashcards FORCE ROW LEVEL SECURITY;

REVOKE ALL ON public.flashcard_sets FROM anon;
REVOKE ALL ON public.flashcards FROM anon;

GRANT USAGE ON SCHEMA public TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.flashcard_sets TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.flashcards TO authenticated;

-- ----------------------------------------------------------------------------
-- 3. RLS Policies (Strict user ownership + parent document/set ownership)
-- ----------------------------------------------------------------------------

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
