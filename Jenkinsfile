pipeline {
    agent any

    environment {
        IMAGE_NAME = 'voyage-flight-api'
        PYTHONUNBUFFERED = '1'
    }

    stages {
        stage('Install and test') {
            steps {
                sh 'python3 -m pip install -r requirements-dev.txt'
                sh 'python3 -m pytest -q'
            }
        }

        stage('Train and track model') {
            steps {
                sh 'python3 -m flight_price_regression.train_model'
            }
        }

        stage('Build container') {
            steps {
                sh 'docker build --target api -t "$IMAGE_NAME:$BUILD_NUMBER" .'
            }
        }

        stage('Publish image') {
            when {
                branch 'main'
            }
            steps {
                withCredentials([usernamePassword(
                    credentialsId: 'docker-registry',
                    usernameVariable: 'REGISTRY_USER',
                    passwordVariable: 'REGISTRY_PASSWORD'
                )]) {
                    sh '''
                        echo "$REGISTRY_PASSWORD" | docker login "$DOCKER_REGISTRY" \
                          --username "$REGISTRY_USER" --password-stdin
                        docker tag "$IMAGE_NAME:$BUILD_NUMBER" \
                          "$DOCKER_REGISTRY/$IMAGE_NAME:$BUILD_NUMBER"
                        docker push "$DOCKER_REGISTRY/$IMAGE_NAME:$BUILD_NUMBER"
                    '''
                }
            }
        }

        stage('Deploy to Kubernetes') {
            when {
                branch 'main'
            }
            steps {
                withCredentials([file(
                    credentialsId: 'kubeconfig',
                    variable: 'KUBECONFIG'
                )]) {
                    sh '''
                        kubectl apply -f k8s/flight-price-api.yaml
                        kubectl set image deployment/mlflow \
                          mlflow="$DOCKER_REGISTRY/$IMAGE_NAME:$BUILD_NUMBER" \
                          --namespace travel-mlops
                        kubectl set image deployment/flight-price-api \
                          flight-api="$DOCKER_REGISTRY/$IMAGE_NAME:$BUILD_NUMBER" \
                          --namespace travel-mlops
                        kubectl rollout status deployment/mlflow \
                          --namespace travel-mlops --timeout=180s
                        kubectl rollout status deployment/flight-price-api \
                          --namespace travel-mlops --timeout=180s
                    '''
                }
            }
        }
    }
}
