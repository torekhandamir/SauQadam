// SauQadam: где искать сервер анализа (DeepLabCut SuperAnimal + модель Zenodo).
// Страница на Vercel обращается к онлайн-серверу (Hugging Face Space), страница на localhost — к 127.0.0.1:8765.
// Переопределить можно в адресе страницы: ?server=https://... (или ?server=off — только браузер).
// remoteServer подставляет tools/build_web.cjs --server при сборке для Vercel.
globalThis.SAUQADAM_CONFIG={
 remoteServer:'',
 localServer:'http://127.0.0.1:8765',
 healthTimeoutMs:180000,  // онлайн-сервер после простоя просыпается 1–2 мин; столько ждём /api/health (локально 1,5 с)
 jobTimeoutMs:240000,     // дольше 4 минут — считаем, что сервер перегружен, и уходим в браузер
 maxMb:30,maxSeconds:30   // если сервер не сообщил свои лимиты
};
