"""Scope workspace rows to the authenticated owner or members."""

VERSION = 89
DESCRIPTION = "workspace owner and member row policies"
SQL = r"""
-- Read membership as the migration owner to avoid recursively re-entering
-- the workspace policies. The caller supplies a workspace, never an identity.
CREATE OR REPLACE FUNCTION public.weft_workspace_access(target_id text, owner_only boolean)
RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER
SET search_path = pg_catalog
SET row_security = off
AS $function$
    WITH caller AS (
        SELECT CASE WHEN current_setting('role') = 'none' THEN session_user::text
                    ELSE current_setting('role') END AS role_name
    )
    SELECT CASE WHEN pg_catalog.has_table_privilege(role_name, 'public.workspaces', 'SELECT')
                  AND pg_catalog.has_table_privilege(role_name, 'public.workspace_members', 'SELECT')
    THEN EXISTS (
        SELECT 1 FROM public.workspaces w
        WHERE w.id = target_id
          AND w.created_by = nullif(current_setting('app.user_id', true), '')
    ) OR (NOT owner_only AND EXISTS (
        SELECT 1 FROM public.workspace_members m
        WHERE m.workspace_id = target_id
          AND m.member_identity->>'user_id' = nullif(current_setting('app.user_id', true), '')
    )) ELSE false END FROM caller;
$function$;

-- Hosted installations can name their runtime role independently of local
-- bootstrap. The helper returns only the bound caller's access decision;
-- table privileges still govern access to rows. Make the ACL independent of
-- the migration owner's default routine privileges.
GRANT EXECUTE ON FUNCTION public.weft_workspace_access(text, boolean) TO PUBLIC;

-- The runner may have committed this DDL before recording the version.
DROP POLICY IF EXISTS workspaces_service ON public.workspaces;
DROP POLICY IF EXISTS workspace_members_service ON public.workspace_members;
DROP POLICY IF EXISTS workspaces_select ON public.workspaces;
DROP POLICY IF EXISTS workspaces_insert ON public.workspaces;
DROP POLICY IF EXISTS workspace_members_select ON public.workspace_members;
DROP POLICY IF EXISTS workspace_members_insert ON public.workspace_members;
DROP POLICY IF EXISTS workspace_members_update ON public.workspace_members;
DROP POLICY IF EXISTS workspace_members_delete ON public.workspace_members;

CREATE POLICY workspaces_select ON public.workspaces FOR SELECT
    USING (public.weft_workspace_access(id, false));
CREATE POLICY workspaces_insert ON public.workspaces FOR INSERT
    WITH CHECK (created_by = nullif(current_setting('app.user_id', true), ''));

CREATE POLICY workspace_members_select ON public.workspace_members FOR SELECT
    USING (public.weft_workspace_access(workspace_id, false));
CREATE POLICY workspace_members_insert ON public.workspace_members FOR INSERT
    WITH CHECK (public.weft_workspace_access(workspace_id, true)
        AND added_by = nullif(current_setting('app.user_id', true), ''));
-- The application only updates role on conflict. Keep the membership key
-- and attribution immutable even when the runtime has table-level UPDATE.
CREATE OR REPLACE FUNCTION public.weft_workspace_member_preserve_identity()
RETURNS trigger
LANGUAGE plpgsql
SET search_path = pg_catalog
AS $function$
BEGIN
    IF (NEW.workspace_id, NEW.member_identity, NEW.added_by, NEW.added_at)
        IS DISTINCT FROM (OLD.workspace_id, OLD.member_identity, OLD.added_by, OLD.added_at)
    THEN
        RAISE EXCEPTION 'workspace membership identity and attribution are immutable'
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$function$;
DROP TRIGGER IF EXISTS workspace_members_preserve_identity ON public.workspace_members;
CREATE TRIGGER workspace_members_preserve_identity
    BEFORE UPDATE ON public.workspace_members FOR EACH ROW
    EXECUTE FUNCTION public.weft_workspace_member_preserve_identity();

CREATE POLICY workspace_members_update ON public.workspace_members FOR UPDATE
    USING (public.weft_workspace_access(workspace_id, true))
    WITH CHECK (public.weft_workspace_access(workspace_id, true));
CREATE POLICY workspace_members_delete ON public.workspace_members FOR DELETE
    USING (public.weft_workspace_access(workspace_id, true)
        AND member_identity->>'user_id' IS DISTINCT FROM
            nullif(current_setting('app.user_id', true), ''));
"""

MIGRATION = (VERSION, DESCRIPTION, SQL)
