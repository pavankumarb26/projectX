export interface AuthSession {
  access_token: string;
  user_id: string;
  role: "family" | "reviewer";
  display_name: string;
}

export interface FactRecord {
  field_name: string;
  value: unknown;
  source: "family_reported" | "document_extracted" | "officially_verified";
  confidence?: string;
  notes?: string;
}

export interface ConflictRecord {
  field_name: string;
  previous_value: unknown;
  new_value: unknown;
  resolved: boolean;
}

export interface CaseStateData {
  case_id: string;
  incident_category: string;
  urgency: string;
  case_status: string;
  happened_at_sea: boolean | null;
  incident_date: string | null;
  incident_location: string | null;
  death_confirmation_status: string;
  documents_available: string[];
  known_facts: Record<string, FactRecord>;
  missing_information: string[];
  conflicting_information: ConflictRecord[];
  next_question_key: string | null;
  next_question_reason: string | null;
  research_references: Record<string, unknown>[];
}

export interface DocumentRequirementItem {
  document_name: string;
  requirement_level: "mandatory" | "conditional";
  condition_note: string;
  purpose_explanation: string;
  family_status: "available" | "missing" | "unverified";
  supporting_source_url: string;
  evidence_status: string;
  supporting_claim_id?: string | null;
}

export interface DocumentChecklistResult {
  scheme_or_procedure_name: string;
  items: DocumentRequirementItem[];
  evidence_status: string;
  supporting_sources: string[];
  note: string;
}

export interface SchemeCaseAnalysis {
  scheme_or_procedure_name: string;
  department: string;
  official_source_url: string;
  go_or_document_reference?: string | null;
  eligibility_status: string;
  evidence_status: string;
  matched_verified_facts: string[];
  failed_verified_facts: string[];
  missing_facts: string[];
  family_reported_only_facts: string[];
  needs_document_verification_facts: string[];
  conflicting_facts: string[];
  human_verification_required: boolean;
  explanation: string;
}

export interface AssistanceActionPlan {
  case_id: string;
  applicable_schemes: SchemeCaseAnalysis[];
  missing_information: string[];
  verified_document_checklist: DocumentChecklistResult[];
  application_preparation_steps: string[];
  responsible_authority?: string | null;
  verified_benefit_amounts: string[];
  next_recommended_action: string;
  human_verification_requirements: string[];
}

export interface PersistedActionPlan {
  id: string;
  case_id: string;
  action_plan: AssistanceActionPlan;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface ClaimEvidence {
  claim_id: string;
  claim_type: string;
  claim_value: unknown;
  chunk_id?: string | null;
  supporting_excerpt: string;
  official_source_url: string;
  verification_status: string;
  jurisdiction: string;
  verified_at?: string | null;
  reviewed_by?: string | null;
  review_notes?: string | null;
}

export interface KnowledgeRecordData {
  id: string;
  scheme_or_procedure_name: string;
  department: string;
  description: string;
  official_source_url: string;
  go_or_document_reference?: string | null;
  jurisdiction: string;
  verification_status: string;
  last_verified_date?: string | null;
  source_version: number;
  claims: ClaimEvidence[];
  verified_rules_sets: Record<string, unknown>[];
}

export interface KnowledgeChunkData {
  id: string;
  knowledge_record_id: string;
  chunk_index: number;
  content: string;
  source_url: string;
}
