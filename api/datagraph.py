from neo4j import GraphDatabase
import os
import logging
from typing import Optional
from .config_manager import ConfigManager

logger = logging.getLogger(__name__)

class DataGraph():
    def __init__(self, uri: Optional[str] = None, username: Optional[str] = None, pw: Optional[str] = None) -> None:
        # Use ConfigManager if parameters not provided
        if not all([uri, username, pw]):
            config_manager = ConfigManager()
            config = config_manager.config
            uri = uri or config.neo4j_uri
            username = username or config.neo4j_user
            pw = pw or config.neo4j_password
        
        # Ensure all parameters are strings at this point
        assert uri is not None and username is not None and pw is not None, "Neo4j connection parameters must be provided either directly or via configuration"
        
        self.driver = None
        auth = (username, pw)
        try:
            self.driver = GraphDatabase.driver(uri=uri, auth=auth)
        except Exception as e:
            logger.error(f"Error creating the driver: {e}")
        self.services = self.get_services()

    def close(self):
        """Close the connection to the kubernetes driver"""
        if self.driver is not None:
            self.driver.close()
        logger.info("neo4j driver closed")
        
    def query(self, query, parameters=None, db=None):
        """Query neo4j database"""
        assert self.driver is not None, "Driver not initialized!"
        session = None
        response = None
        try: 
            session = self.driver.session(database=db) if db is not None else self.driver.session() 
            result = session.run(query, parameters)
            response = [record.data() for record in result]  # Convert records to dictionaries
        except Exception as e:
            logger.error(f"Query failed: {e}")
        finally: 
            if session is not None:
                session.close()
        return response
    
    def drop_datagraph(self, confirmation: Optional[bool] = None):
        """Drop all nodes and relationships in the database after confirmation.

        Args:
            confirmation (Optional[bool]): If True, skip prompt and drop data. If False, skip drop. If None, prompt user.
        """
        if confirmation is None:
            user_input = input("Are you sure you want to drop all data in the database? Type 'yes' to confirm: ")
            confirmed = user_input.lower() == 'yes'
        else:
            confirmed = confirmation

        if confirmed:
            try:
                self.query("MATCH (n) DETACH DELETE n")
                logger.info("All data has been dropped from the database.")
            except Exception as e:
                logger.error(f"Failed to drop all data: {e}")
        else:
            logger.info("Operation canceled.")

    def create_datagraph(self, file_path: str):
        """Create the datagraph by executing queries from a file."""
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return
        
        try:
            with open(file_path, 'r') as file:
                queries = file.read()
            
            # Remove comments (// ...) before splitting
            lines = []
            for line in queries.split('\n'):
                # Remove everything after //
                comment_idx = line.find('//')
                if comment_idx != -1:
                    line = line[:comment_idx]
                lines.append(line)
            queries = '\n'.join(lines)
            
            # Split queries by semicolon and execute each query
            query_count = 0
            for query in queries.split(';'):
                query = query.strip()
                if query:  # Skip empty queries
                    result = self.query(query)
                    query_count += 1
                    if result is None:
                        logger.warning(f"Query {query_count} returned None or failed: {query[:50]}...")
            logger.info(f"Datagraph created successfully. Executed {query_count} queries.")
        except Exception as e:
            logger.error(f"Failed to create datagraph: {e}")

    def get_services(self) -> list:
        """Return all the kubernetes services in the cluster"""
        result = self.query("MATCH (s:Service) RETURN s.name")
        services = [record["s.name"] for record in result] if result else []
        return services
    
    def get_names(self) -> list:
        """Every node of the graph: services, databases and caches"""
        return sorted(record["name"] for record in self.query("MATCH (n) WHERE n.name IS NOT NULL RETURN n.name AS name") or [])

    def get_used_by(self, name: str) -> list:
        """Return the services that call the given service, or that use the given database or cache"""
        result = self.query("MATCH (s:Service)-[:CALLS|USES]->(n {name: $name}) RETURN DISTINCT s.name AS name", {"name": name})
        return sorted(record["name"] for record in result or [])

    def get_services_used_by(self, service: str) -> list:
        """Return all the services that are used by the given service to complete its tasks: none for a database, a cache or an
        unknown name"""
        query = "MATCH (s:Service {name: $service_name})-[:CALLS]->(c:Service) RETURN c.name"
        params = {"service_name": service}
        result = self.query(query, params)
        services_used = [record["c.name"] for record in result] if result else []
        return services_used
    
    def get_dependencies(self, service: str) -> dict:
        """The databases and caches of a service, {name: type}: none for a service without any or an unknown name"""
        query = """
        MATCH (s:Service {name: $service_name})-[:USES]->(dependency)
        RETURN dependency.name AS dependencyName, labels(dependency)[0] AS dependencyType
        """
        params = {"service_name": service}
        result = self.query(query, params)

        return {record["dependencyName"]: record["dependencyType"] for record in result or []}
    
    def get_service_summary(self, service: str) -> str:
        """
        Generates a summary of a given service, including the services it calls and its dependencies (for LLM purposes).
        """
        if service not in self.services:
            return f"The service {service} doesn't exist in the cluster."
        services_used = self.get_services_used_by(service)
        dependencies = self.get_dependencies(service)

        summary = f"The service {service} "
        if len(services_used) > 0:
            summary += f"uses {len(services_used)} services to complete its tasks: {', '.join(services_used)}."
        else:
            summary += f"doesn't use any other services to complete its tasks."

        if isinstance(dependencies, dict) and len(dependencies) > 0:
            summary += f" It has the following {len(dependencies.keys())} dependencies: " + ", ".join([f"{name} ({dep_type})" for name, dep_type in dependencies.items()]) + "."

        return summary