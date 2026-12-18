# The UI: build it with Node, then serve the static files with nginx. Build context is the project root.
FROM node:24-alpine AS build
WORKDIR /web
# package files first, so the install layer is cached until the dependencies change
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM nginx:1.27-alpine
COPY docker/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /web/dist /usr/share/nginx/html
