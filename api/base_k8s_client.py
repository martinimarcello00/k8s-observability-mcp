from kubernetes import client, config
from abc import ABC
import os
import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Astronomy Shop injects its faults through flagd feature flags: the agent has to localize the faulty service, not read which flag is on

# regex which finds every mention to feature flag and derivative
MECHANISM = re.compile(r"flagd|flagservice|feature[ _]?flag", re.IGNORECASE)
# Demo 3.1.0 messages announcing an active flag, e.g. "Warning: FeatureFlag 'kafkaQueueProblems' is activated, overloading queue now."
FLAG_ANNOUNCEMENT = re.compile(r"feature ?flag\s*'?\w*'?\s*(?:is\s+)?(?:enabled|activated)\b(?:,\s*)?", re.IGNORECASE)

def hide_flag_announcement(text: str) -> str:
    """Drop the flag announcement and keep the symptom: "Warning: overloading queue now." """
    hidden, count = FLAG_ANNOUNCEMENT.subn("", text)
    return hidden.rstrip() if count else text

def unscheduled(pod) -> tuple:
    """(reason, message) of a pod that has no container yet, from its PodScheduled condition when the scheduler refused it."""
    refused = next((c for c in pod.status.conditions or [] if c.type == "PodScheduled" and c.status == "False"), None)
    source = refused or pod.status
    return source.reason or "Unknown", source.message or "Waiting for scheduling or resources."

class BaseK8sClient(ABC):
    """Base class for Kubernetes API interactions"""
    
    def __init__(self, namespace: Optional[str] = None):
        self.namespace = namespace or os.environ.get("TARGET_NAMESPACE", "default")
        self._k8s_client = None
        self._services_cache = None
        self._pods_cache = None
    
    @property
    def k8s_client(self):
        """Lazy initialization of Kubernetes client"""
        if self._k8s_client is None:
            try:
                config.load_kube_config()
                self._k8s_client = client.CoreV1Api()
            except Exception as e:
                logger.error(f"Failed to initialize Kubernetes client: {e}")
                raise
        return self._k8s_client
    
    def get_services_list(self, use_cache: bool = True):
        """Get all service names in the namespace with caching"""
        if not use_cache or self._services_cache is None:
            try:
                if self.namespace:
                    service_list = self.k8s_client.list_namespaced_service(self.namespace)
                else:
                    service_list = self.k8s_client.list_service_for_all_namespaces()
                
                self._services_cache = [service.metadata.name for service in service_list.items
                                        if not MECHANISM.search(service.metadata.name)]
            except Exception as e:
                logger.error(f"Failed to get services list: {e}")
                return []
        
        return self._services_cache
    
    def get_pods_list(self, use_cache: bool = True):
        """Get all pod names in the namespace with caching"""
        if not use_cache or self._pods_cache is None:
            try:
                pod_list = self.k8s_client.list_namespaced_pod(self.namespace)
                self._pods_cache = [pod.metadata.name for pod in pod_list.items if not MECHANISM.search(pod.metadata.name)]
            except Exception as e:
                logger.error(f"Failed to get pods list: {e}")
                return []
        
        return self._pods_cache

    def get_pods_from_service(self, service: str):
        """Return all the pods connected to a service"""
        results = {
            "service_name": service,
            "namespace": self.namespace,
            "pods": []
        }
        
        if service not in self.get_services_list():
            results["error"] = f"The service {service} does not exist in the {self.namespace} namespace."
            return results
        
        try:
            requested_svc = self.k8s_client.read_namespaced_service(service, self.namespace)
            # Kubernetes objects have complex types, use type: ignore
            if not hasattr(requested_svc, 'spec') or not hasattr(requested_svc.spec, 'selector'):  # type: ignore
                results["error"] = f"Service {service} does not have a valid selector."
                return results
                
            selector = requested_svc.spec.selector  # type: ignore
            if not selector:
                results["error"] = f"Service {service} has no selector configured."
                return results
                
            label_selector = ",".join([f"{k}={v}" for k, v in selector.items()])
            pods = self.k8s_client.list_namespaced_pod(self.namespace, label_selector=label_selector)
            
            for pod in pods.items:  # type: ignore
                # A pod in CrashLoopBackOff has phase Running: the phase alone hides it
                containers = pod.status.container_statuses or []
                entry = {
                    "pod_name": pod.metadata.name,
                    "pod_status": pod.status.phase,
                    "ready": f"{sum(bool(c.ready) for c in containers)}/{len(pod.spec.containers)}",
                    "restarts": sum(c.restart_count for c in containers)
                }
                waiting = [c.state.waiting.reason for c in containers if c.state and c.state.waiting]
                if waiting or not containers:
                    entry["reason"] = ", ".join(map(str, waiting)) or unscheduled(pod)[0]
                results["pods"].append(entry)
            if not results["pods"]:
                results["info"] = f"No pod matches the selector of {service} ({label_selector}): nothing answers the calls to this service."
        except Exception as e:
            results["error"] = f"Failed to get pods for service {service}: {str(e)}"
            
        return results
    
    def get_services_from_pod(self, pod_name: str):
        """Return the service(s) that select a given pod."""

        results = {
            "pod_name": pod_name,
            "namespace": self.namespace,
            "services": []
        }
        
        if pod_name not in self.get_pods_list():
            results["error"] = f"The pod {pod_name} does not exist in the {self.namespace} namespace."
            return results
        
        try:
            # Get the pod and its labels
            pod = self.k8s_client.read_namespaced_pod(pod_name, self.namespace)
            pod_labels = pod.metadata.labels  # type: ignore
            
            if not pod_labels:
                results["error"] = f"Pod {pod_name} has no labels."
                return results
            
            # Get all services in the namespace
            service_list = self.k8s_client.list_namespaced_service(self.namespace)
            
            # Check which services select this pod
            for service in service_list.items:  # type: ignore
                if not hasattr(service, 'spec') or not hasattr(service.spec, 'selector'):  # type: ignore
                    continue
                
                selector = service.spec.selector  # type: ignore
                if not selector:
                    continue
                
                # Check if all selector labels match the pod's labels
                if all(pod_labels.get(k) == v for k, v in selector.items()):
                    results["services"].append({
                        "service_name": service.metadata.name,  # type: ignore
                        "selector": selector
                    })
            
            if not results["services"]:
                results["info"] = f"No services found selecting pod {pod_name}."
                
        except Exception as e:
            results["error"] = f"Failed to get services for pod {pod_name}: {str(e)}"
            
        return results
    
    def refresh_cache(self):
        """Refresh the cached services and pods"""
        self._services_cache = None
        self._pods_cache = None