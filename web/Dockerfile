# Web app image (Next.js standalone server). Build from the web/ folder:
#   docker build -t finsight-web web
# FINSIGHT_API_URL and FINSIGHT_API_KEY are read at runtime, so one image works in every environment.
FROM node:22-slim AS builder
WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1
COPY package.json package-lock.json ./
RUN npm ci --legacy-peer-deps
COPY . .
RUN NEXT_OUTPUT=standalone npm run build

FROM node:22-slim
WORKDIR /app
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 HOSTNAME=0.0.0.0 PORT=3000
COPY --from=builder --chown=node:node /app/.next/standalone ./
COPY --from=builder --chown=node:node /app/.next/static ./.next/static
COPY --from=builder --chown=node:node /app/public ./public
USER 1000
EXPOSE 3000
CMD ["node", "server.js"]
