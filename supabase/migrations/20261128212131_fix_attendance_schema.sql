-- Add lecturer assignment to units

ALTER TABLE public.tblunit
ADD COLUMN IF NOT EXISTS lecturerid INTEGER
REFERENCES public.tbllecturer(id)
ON DELETE SET NULL;

-- Index for faster lecturer-unit queries

CREATE INDEX IF NOT EXISTS idx_tblunit_lecturerid
ON public.tblunit(lecturerid);