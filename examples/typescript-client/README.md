# TypeScript client example

Uses the local package, so it works before anything is published to npm. Needs Node.js 23.6 or
22.18 and later, which run TypeScript files directly.

```bash
streamlens demo --no-browser                       # in another terminal

npm install && npm run build -w @streamlens/client # once, in the repository root
cd examples/typescript-client
npm install
npm start
```
