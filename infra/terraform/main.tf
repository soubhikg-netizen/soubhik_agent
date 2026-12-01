locals {
  required_apis = toset([
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudtrace.googleapis.com",
    "logging.googleapis.com",
    "aiplatform.googleapis.com",
  ])
}

# ------------------------------------------------------------------------------
# Enable required Google Cloud APIs
# ------------------------------------------------------------------------------
resource "google_project_service" "enabled_apis" {
  for_each           = local.required_apis
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

# ------------------------------------------------------------------------------
# Artifact Registry Docker repository
# ------------------------------------------------------------------------------
resource "google_artifact_registry_repository" "blog_agent_repo" {
  location      = var.region
  repository_id = "${var.service_name}-repo"
  description   = "Container images for the Google ADK Automated Blog Writer Agent."
  format        = "DOCKER"

  depends_on = [google_project_service.enabled_apis]
}

# ------------------------------------------------------------------------------
# Least-privilege runtime Service Account
# ------------------------------------------------------------------------------
resource "google_service_account" "runtime_sa" {
  account_id   = "${var.service_name}-sa"
  display_name = "Automated Blog Writer Agent Runtime SA"
  description  = "Least-privilege service account for Cloud Run, Secret Manager, Vertex AI, and Cloud Trace."
}

resource "google_project_iam_member" "runtime_roles" {
  for_each = toset([
    "roles/cloudtrace.agent",
    "roles/logging.logWriter",
    "roles/aiplatform.user",
  ])
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.runtime_sa.email}"
}

# ------------------------------------------------------------------------------
# Google Cloud Secret Manager secrets (populated out-of-band; never in Terraform state!)
# ------------------------------------------------------------------------------
resource "google_secret_manager_secret" "google_api_key" {
  secret_id = "${var.service_name}-google-api-key"

  replication {
    auto {}
  }

  depends_on = [google_project_service.enabled_apis]
}

resource "google_secret_manager_secret_iam_member" "google_api_key_accessor" {
  secret_id = google_secret_manager_secret.google_api_key.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.runtime_sa.email}"
}

resource "google_secret_manager_secret" "openai_api_key" {
  secret_id = "${var.service_name}-openai-api-key"

  replication {
    auto {}
  }

  depends_on = [google_project_service.enabled_apis]
}

resource "google_secret_manager_secret_iam_member" "openai_api_key_accessor" {
  secret_id = google_secret_manager_secret.openai_api_key.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.runtime_sa.email}"
}

# ------------------------------------------------------------------------------
# Cloud Run v2 Service with Secret Manager injection & health probes
# ------------------------------------------------------------------------------
resource "google_cloud_run_v2_service" "blog_agent" {
  name     = var.service_name
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    service_account = google_service_account.runtime_sa.email

    scaling {
      min_instance_count = 0
      max_instance_count = 5
    }

    containers {
      image = var.container_image

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "2"
          memory = "1Gi"
        }
      }

      env {
        name  = "APP_ENV"
        value = "production"
      }
      env {
        name  = "GCP_PROJECT_ID"
        value = var.project_id
      }
      env {
        name  = "SECRET_MANAGER_ENABLED"
        value = "true"
      }
      env {
        name  = "GOOGLE_API_KEY_SECRET_NAME"
        value = google_secret_manager_secret.google_api_key.secret_id
      }
      env {
        name  = "BLOG_AGENT_PROVIDER"
        value = "gemini"
      }
      env {
        name  = "GEMINI_FAST_MODEL"
        value = var.gemini_fast_model
      }
      env {
        name  = "GEMINI_REASONING_MODEL"
        value = var.gemini_reasoning_model
      }
      env {
        name  = "OTEL_SERVICE_NAME"
        value = var.service_name
      }
      env {
        name  = "OTEL_EXPORTER_OTLP_ENDPOINT"
        value = var.otel_endpoint
      }
      env {
        name  = "LOG_LEVEL"
        value = "INFO"
      }

      # Secure Secret Manager credential injection into runtime container
      env {
        name = "GOOGLE_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.google_api_key.secret_id
            version = "latest"
          }
        }
      }

      startup_probe {
        http_get {
          path = "/api/health"
        }
        initial_delay_seconds = 5
        period_seconds        = 10
        failure_threshold     = 5
      }

      liveness_probe {
        http_get {
          path = "/api/health"
        }
        period_seconds = 30
      }
    }
  }

  depends_on = [
    google_project_service.enabled_apis,
    google_secret_manager_secret_iam_member.google_api_key_accessor,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "public_invoker" {
  count    = var.allow_unauthenticated ? 1 : 0
  name     = google_cloud_run_v2_service.blog_agent.name
  location = google_cloud_run_v2_service.blog_agent.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}
