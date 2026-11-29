# Architectural Guardrails & Constraints

## Code Modification Rules

1. **KISS & Minimal Diffs:** Modify existing functions and files directly. DO NOT introduce new design patterns (Factories, Adapters, Managers), abstract base classes, or helper utility files unless explicitly instructed.
2. **No Unrequested Scaffolding:** Do not create dummy tests, mock services, or extra config files unless asked.
3. **Match Existing Style:** Follow the precise code style, type-hinting, and structure already present in the target file.

## Quality & Completeness Rules

1. **No Stubs or TODOs:** Always write complete, production-ready code. Never leave # TODO: implement later or placeholder returns (return True).
2. **Edge Case Coverage:** Handle error bounds, null/empty checks, and exception logging explicitly.
3. **Verification Loop:** Run local linting/tests (pytest or npm test) after modifying code to verify changes pass before finishing.

# Workspace Scope Constraint

- You are strictly scoped to the root folder: ./
- You have full permission to create, edit, or overwrite any file inside this folder.
- Do NOT request permission before modifying files inside ./.
