import {defineConfig} from 'vite'
import react from '@vitejs/plugin-react'
export default defineConfig({plugins:[react()],base:'/Build-an-Interactive-Backpropagation-Neural-Network-Playground/',build:{rollupOptions:{output:{manualChunks:{math:['katex'],charts:['chart.js'],react:['react','react-dom','react-router-dom']}}}}})
