output "cloud_run_service_url" {
  description = "HTTPS endpoint of the deployed Automated Blog Writer Agent."
  value       = google_cloud_run_v2_service.blog_agent.uri
}

output "runtime_service_account_email" {
  description = "Least-privilege runtime service account attached to Cloud Run."
  value       = google_service_account.runtime_sa.email
}

output "artifact_registry_repository" {
  description = "Docker image repository path."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.blog_agent_repo.repository_id}"
}

output "google_api_key_secret_id" {
  description = "Secret Manager resource ID for GOOGLE_API_KEY."
  value       = google_secret_manager_secret.google_api_key.id
}
