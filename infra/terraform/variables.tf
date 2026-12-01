variable "project_id" {
  description = "Google Cloud Project ID where the Automated Blog Writer Agent is deployed."
  type        = string
}

variable "region" {
  description = "GCP region for Cloud Run and Artifact Registry resources."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Cloud Run service name and resource prefix."
  type        = string
  default     = "soubhik-blog-agent"
}

variable "container_image" {
  description = "Full Artifact Registry container image URI (including tag or digest)."
  type        = string
}

variable "gemini_fast_model" {
  description = "Low-latency Gemini model for search grounding, planning, and interactive chat."
  type        = string
  default     = "gemini-2.5-flash"
}

variable "gemini_reasoning_model" {
  description = "High-reasoning Gemini model for long-form writing, critique, and editorial polish."
  type        = string
  default     = "gemini-2.5-pro"
}

variable "otel_endpoint" {
  description = "Optional OpenTelemetry OTLP HTTP collector endpoint (leave empty for Cloud Trace / default)."
  type        = string
  default     = ""
}

variable "allow_unauthenticated" {
  description = "Whether to grant public invoker access (set false for private IAM-gated deployments)."
  type        = bool
  default     = false
}
