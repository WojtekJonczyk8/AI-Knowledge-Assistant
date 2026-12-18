import { ApiErrorBody } from "./schemas";

/** An error the API reported (or that we detected before sending). `code` is from the contract. */
export class ApiError extends Error {
  constructor(
    readonly code: string,
    message: string,
    readonly status?: number,
    readonly details?: { field: string; message: string }[],
  ) {
    super(message);
  }
}

/** Read a non-2xx response. A proxy may answer with HTML instead of the contract's JSON body. */
export async function errorFromResponse(response: Response): Promise<ApiError> {
  const parsed = ApiErrorBody.safeParse(await response.json().catch(() => null));
  return parsed.success
    ? new ApiError(parsed.data.error.code, parsed.data.error.message, response.status, parsed.data.error.details)
    : new ApiError("http_error", `The server answered with HTTP ${response.status}.`, response.status);
}
